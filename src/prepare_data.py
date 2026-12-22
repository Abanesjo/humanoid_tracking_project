# Prepare 14-keypoint 2D/3D labels from URDF + Vicon poses, save resized images
# and training backgrounds, and run torchvision Keypoint R-CNN for human overlap.
# Keypoint R-CNN ref: https://pytorch.org/vision/stable/models/keypoint_rcnn.html

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    KeypointRCNN_ResNet50_FPN_Weights,
    keypointrcnn_resnet50_fpn,
)
from torchvision.ops import box_iou
from torchvision.transforms import functional as TF

CAMERAS = ("zed_left", "zed_center", "zed_right")
W_FULL, H_FULL = 1920.0, 1080.0
IN_W, IN_H = 512, 288
DET_W, DET_H = 640, 360

# (name, urdf_link, local_offset_m)
KEYPOINTS = [
    ("head", "head_link", (0.0053, 0.0003, 0.4499)),
    ("pelvis", "pelvis", (0.0, 0.0, 0.0)),
    ("left_shoulder", "left_shoulder_pitch_link", (0.0, 0.035, -0.011)),
    ("right_shoulder", "right_shoulder_pitch_link", (0.0, -0.035, -0.011)),
    ("left_elbow", "left_elbow_link", (0.0, 0.0, 0.0)),
    ("right_elbow", "right_elbow_link", (0.0, 0.0, 0.0)),
    ("left_wrist", "left_rubber_hand", (0.0, 0.0, 0.0)),
    ("right_wrist", "right_rubber_hand", (0.0, 0.0, 0.0)),
    ("left_hip", "left_hip_roll_link", (0.0, 0.0, 0.0)),
    ("right_hip", "right_hip_roll_link", (0.0, 0.0, 0.0)),
    ("left_knee", "left_knee_link", (0.0, 0.0, 0.0)),
    ("right_knee", "right_knee_link", (0.0, 0.0, 0.0)),
    ("left_ankle", "left_ankle_roll_link", (0.0, 0.0, 0.0)),
    ("right_ankle", "right_ankle_roll_link", (0.0, 0.0, 0.0)),
]
KEYPOINT_NAMES = [k[0] for k in KEYPOINTS]
FLIP_PAIRS = [(2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)]
SKELETON_EDGES = [
    (0, 1), (0, 2), (0, 3), (2, 3), (2, 4), (4, 6), (3, 5), (5, 7),
    (1, 8), (1, 9), (8, 10), (10, 12), (9, 11), (11, 13),
]
COCO_TO_G1 = [
    (0, 0), (5, 2), (6, 3), (7, 4), (8, 5), (9, 6), (10, 7),
    (11, 8), (12, 9), (13, 10), (14, 11), (15, 12), (16, 13),
]


def load_urdf_joints(urdf_path):
    # Parse URDF joints and sort them from pelvis outward for forward kinematics.
    root = ET.parse(urdf_path).getroot()
    raw = []
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = [float(x) for x in o.attrib.get("xyz", "0 0 0").split()] if o is not None else [0, 0, 0]
        rpy = [float(x) for x in o.attrib.get("rpy", "0 0 0").split()] if o is not None else [0, 0, 0]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        T[:3, 3] = xyz
        ax = j.find("axis")
        axis = np.array([float(x) for x in ax.attrib["xyz"].split()]) if ax is not None else np.array([0, 0, 1.0])
        raw.append((j.attrib["name"], j.attrib["type"], j.find("parent").attrib["link"], j.find("child").attrib["link"], T, axis))

    ordered, seen = [], {"pelvis"}
    while raw:
        rem = []
        for item in raw:
            if item[2] in seen:
                ordered.append(item)
                seen.add(item[3])
            else:
                rem.append(item)
        raw = rem
    return ordered


def compute_keypoints_3d(joints, pelvis_xyz, pelvis_quat, q_map):
    # Compute world-frame 3D coordinates of all 14 keypoints via URDF forward kinematics.
    T_pel = np.eye(4)
    T_pel[:3, :3] = Rotation.from_quat(pelvis_quat).as_matrix()
    T_pel[:3, 3] = pelvis_xyz
    T = {"pelvis": T_pel}
    for name, jtype, parent, child, T_orig, axis in joints:
        T_loc = T_orig
        if jtype in ("revolute", "continuous") and q_map.get(name, 0.0) != 0.0:
            R = np.eye(4)
            R[:3, :3] = Rotation.from_rotvec(axis * q_map[name]).as_matrix()
            T_loc = T_orig @ R
        T[child] = T[parent] @ T_loc
    return np.array([T[link][:3, :3] @ np.asarray(off) + T[link][:3, 3] for _, link, off in KEYPOINTS])


def split_frames_chronological(frame_ids, val_frac=0.12, test_frac=0.23, gap=10):
    # Chronologically split frame indices using sklearn train_test_split with a boundary gap.
    tr_ids, tmp_ids = train_test_split(frame_ids, test_size=val_frac + test_frac, shuffle=False)
    va_ids, te_ids = train_test_split(tmp_ids, test_size=test_frac / (val_frac + test_frac), shuffle=False)
    split_map = {int(f): "train" for f in tr_ids[:-gap]}
    split_map.update({int(f): "val" for f in va_ids[gap:-gap]})
    split_map.update({int(f): "test" for f in te_ids[gap:]})
    return split_map


def box_overlap_ratio(occ, target):
    # Return the fraction of the target bounding box covered by the occluder box.
    ix = max(0.0, min(occ[2], target[2]) - max(occ[0], target[0]))
    iy = max(0.0, min(occ[3], target[3]) - max(occ[1], target[1]))
    area = max(0.0, target[2] - target[0]) * max(0.0, target[3] - target[1])
    return float((ix * iy) / (area + 1e-6))


def is_red_shirt(img_t, box):
    # Check whether a candidate detection box contains the human operator's red shirt.
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(DET_W, int(box[2])), min(DET_H, int(box[3]))
    if x1 <= x0 or y1 <= y0:
        return False
    p = img_t[:, y0:y1, x0:x1]
    red = ((p[0] - torch.maximum(p[1], p[2])) > (40.0 / 255.0)) & (p[0] > (95.0 / 255.0))
    return float(red.float().mean()) > 0.025


class PrepImages(Dataset):
    # Resize each dataset frame for Keypoint R-CNN and save a 512x288 copy for fast training.
    def __init__(self, ds_dir, img_dir, paths):
        # Store source directory, resized output directory, and relative image paths.
        self.ds_dir, self.img_dir, self.paths = ds_dir, img_dir, paths

    def __len__(self):
        # Return total number of images.
        return len(self.paths)

    def __getitem__(self, i):
        # Load image, save resized training copy if absent, and return tensor for detection.
        im = Image.open(self.ds_dir / self.paths[i]).convert("RGB")
        dst = self.img_dir / self.paths[i]
        if not dst.is_file():
            im.resize((IN_W, IN_H), Image.Resampling.BILINEAR).save(dst, quality=92)
        return TF.to_tensor(im.resize((DET_W, DET_H)))


def main():
    # Project 3D URDF keypoints into all views, save training backgrounds, and label human overlap.
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--urdf", type=Path, default=Path("assets/g1_29_default.urdf"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    calib = json.loads((args.dataset / "calibration.json").read_text())
    frames = pd.read_csv(args.dataset / "frames.csv")
    valid = frames[frames["valid_sync"] == 1].sort_values(["frame_idx", "camera"])
    joint_names = calib["metadata"]["joint_names"]
    P_map = {c: np.array(calib["cameras"][c]["P_world_to_pixel"]) for c in CAMERAS}
    joints = load_urdf_joints(args.urdf)
    split_map = split_frames_chronological(np.sort(valid["frame_idx"].unique()))

    rows = []
    for _, r in valid.iterrows():
        split = split_map.get(int(r["frame_idx"]))
        if split is None:
            continue
        q_map = {n: float(r[f"joint_{n}"]) for n in joint_names}
        kp3 = compute_keypoints_3d(
            joints,
            [r["pelvis_x"], r["pelvis_y"], r["pelvis_z"]],
            [r["pelvis_qx"], r["pelvis_qy"], r["pelvis_qz"], r["pelvis_qw"]],
            q_map,
        )
        uvw = np.hstack([kp3, np.ones((len(kp3), 1))]) @ P_map[r["camera"]].T
        uv = uvw[:, :2] / np.maximum(uvw[:, 2:3], 1e-6)
        vis = (uvw[:, 2] > 0.3) & (uv[:, 0] >= 0) & (uv[:, 0] < W_FULL) & (uv[:, 1] >= 0) & (uv[:, 1] < H_FULL)
        if vis.sum() < 10:
            continue

        vuv = uv[vis]
        px = 0.22 * max(float(np.ptp(vuv[:, 0])), 40.0) + 18.0
        py = 0.14 * max(float(np.ptp(vuv[:, 1])), 80.0) + 18.0
        rec = {
            "frame_idx": int(r["frame_idx"]), "camera": r["camera"], "image_path": r["image_path"],
            "split": split, "t_rel_sec": float(r["t_rel_sec"]),
            "bbox_x0": max(0.0, vuv[:, 0].min() - px), "bbox_y0": max(0.0, vuv[:, 1].min() - py),
            "bbox_x1": min(W_FULL - 1, vuv[:, 0].max() + px), "bbox_y1": min(H_FULL - 1, vuv[:, 1].max() + py),
        }
        for k in range(len(KEYPOINTS)):
            rec.update({
                f"kp{k}_u": uv[k, 0], f"kp{k}_v": uv[k, 1], f"kp{k}_valid": int(vis[k]),
                f"kp{k}_x3d": kp3[k, 0], f"kp{k}_y3d": kp3[k, 1], f"kp{k}_z3d": kp3[k, 2],
            })
        rows.append(rec)

    df = pd.DataFrame(rows)
    img_dir = args.out / "images"
    for sub in {Path(p).parent for p in df["image_path"]}:
        (img_dir / sub).mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).to(device).eval()
    loader = DataLoader(PrepImages(args.dataset, img_dir, df["image_path"].tolist()), batch_size=16, num_workers=6)

    sx, sy = W_FULL / DET_W, H_FULL / DET_H
    n = len(df)
    h_pres, h_occ = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    h_box = np.zeros((n, 4), dtype=np.float32)
    coco_human, coco_det_robot = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    coco_top_mpe, coco_rob_mpe = np.full(n, np.nan), np.full(n, np.nan)

    rboxes = df[["bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1"]].to_numpy(np.float32, copy=True)
    gt_u = df[[f"kp{k}_u" for k in range(len(KEYPOINTS))]].to_numpy()
    gt_v = df[[f"kp{k}_v" for k in range(len(KEYPOINTS))]].to_numpy()
    gt_m = df[[f"kp{k}_valid" for k in range(len(KEYPOINTS))]].to_numpy()

    def coco_mpe(kp_xy, i):
        # Compute mean pixel error between a COCO 17-keypoint prediction and 14 G1 keypoints.
        errs = [np.hypot(kp_xy[c, 0] - gt_u[i, g], kp_xy[c, 1] - gt_v[i, g]) for c, g in COCO_TO_G1 if gt_m[i, g]]
        if gt_m[i, 1]:
            errs.append(np.hypot(0.5 * (kp_xy[11, 0] + kp_xy[12, 0]) - gt_u[i, 1], 0.5 * (kp_xy[11, 1] + kp_xy[12, 1]) - gt_v[i, 1]))
        return float(np.mean(errs))

    idx = 0
    with torch.no_grad():
        for batch in loader:
            preds = det([im.to(device) for im in batch])
            for img_t, p in zip(batch, preds):
                i = idx
                idx += 1
                keep = p["scores"].cpu().numpy() >= 0.70
                if not keep.any():
                    continue
                boxes = p["boxes"].cpu().numpy()[keep]
                bfull = boxes * np.array([sx, sy, sx, sy], dtype=np.float32)
                kfull = p["keypoints"].cpu().numpy()[keep, :, :2] * np.array([sx, sy])
                ious = box_iou(torch.from_numpy(bfull), torch.from_numpy(rboxes[i:i + 1])).squeeze(1).numpy()

                coco_human[i] = int(is_red_shirt(img_t, boxes[0]) or ious[0] < 0.25)
                coco_top_mpe[i] = coco_mpe(kfull[0], i)

                best_riou, best_rj = 0.0, -1
                for j in range(len(boxes)):
                    if is_red_shirt(img_t, boxes[j]) or ious[j] < 0.30:
                        if not h_pres[i]:
                            h_pres[i], h_box[i] = 1, bfull[j]
                            in_h = ((gt_m[i] > 0) & (gt_u[i] >= bfull[j, 0]) & (gt_u[i] <= bfull[j, 2]) & (gt_v[i] >= bfull[j, 1]) & (gt_v[i] <= bfull[j, 3])).sum()
                            h_occ[i] = int(box_overlap_ratio(bfull[j], rboxes[i]) >= 0.15 or in_h >= 2)
                    elif ious[j] > best_riou:
                        best_riou, best_rj = float(ious[j]), j
                if best_rj >= 0 and best_riou >= 0.30:
                    coco_det_robot[i] = 1
                    coco_rob_mpe[i] = coco_mpe(kfull[best_rj], i)

    # Save training-only median room backgrounds for synthesizing human-only negative frames.
    bg_dir = args.out / "backgrounds"
    bg_dir.mkdir(exist_ok=True)
    for cam in CAMERAS:
        sub = df[(df["camera"] == cam) & (df["split"] == "train")]
        picks = np.linspace(0, len(sub) - 1, min(60, len(sub)), dtype=int)
        stack = [np.asarray(Image.open(img_dir / sub.iloc[k]["image_path"])) for k in picks]
        Image.fromarray(np.median(stack, axis=0).astype(np.uint8)).save(bg_dir / f"{cam}.jpg", quality=95)

    df["human_present"] = h_pres
    df[["human_x0", "human_y0", "human_x1", "human_y1"]] = h_box
    df["human_occludes"] = h_occ
    df["coco_top_is_human"] = coco_human
    df["coco_det_robot"] = coco_det_robot
    df["coco_top_mpe"] = coco_top_mpe
    df["coco_rob_mpe"] = coco_rob_mpe
    df.to_csv(args.out / "labels.csv", index=False)
    print(df["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
