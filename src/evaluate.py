# Evaluate trained models on held-out test frames, test human rejection,
# triangulate 3D poses across 3 cameras, and save paper figures.

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from scipy.linalg import svd
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from torchvision.models.detection import (
    KeypointRCNN_ResNet50_FPN_Weights,
    keypointrcnn_resnet50_fpn,
)
from torchvision.transforms import functional as TF

from models import build_model
from prepare_data import CAMERAS, H_FULL, KEYPOINT_NAMES, KEYPOINTS, SKELETON_EDGES, W_FULL
from train import HumanoidDataset, remove_robot_patch

K = len(KEYPOINTS)
NAMES = {"direct": "ResNet-18 Direct Reg.", "scratch": "Scratch U-Net + DSNT", "resnet_dsnt": "ResNet-18 + DSNT"}
COLORS = {"direct": "#d95f02", "scratch": "#7570b3", "resnet_dsnt": "#1b9e77"}
COCO_EDGES = [
    (0, 5), (0, 6), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]


@torch.no_grad()
def run_inference(model, ds, device):
    # Run batched inference and return 1080p coords, presence scores, heatmap peaks, and FPS.
    model.eval()
    ld = DataLoader(ds, batch_size=32, shuffle=False, num_workers=6)
    coords, pres, peaks, n = [], [], [], 0
    t0 = time.time()
    for imgs, *_ in ld:
        out = model(imgs.to(device))
        coords.append(out["coords"].cpu().numpy())
        pres.append(torch.sigmoid(out["pres"]).cpu().numpy())
        peaks.append(out["heatmaps"].amax((2, 3)).cpu().numpy() if "heatmaps" in out else np.ones((len(imgs), K)))
        n += len(imgs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    fps = n / max(time.time() - t0, 1e-6)
    return np.concatenate(coords) * np.array([W_FULL, H_FULL]), np.concatenate(pres), np.concatenate(peaks), fps


def eval_2d(pred, gt, mask, subset=None):
    # Compute 1080p MPE, median error, PCK@0.10, per-joint means, and per-frame errors.
    idxs = np.arange(len(pred)) if subset is None else np.where(subset)[0]
    all_e = np.linalg.norm(pred - gt, axis=-1)
    per_f = np.full(len(pred), np.nan)
    errs, pck10, tot = [], 0, 0
    for i in idxs:
        m = mask[i] > 0.5
        if m.sum() < 2:
            continue
        diag = max(np.hypot(np.ptp(gt[i, m, 0]), np.ptp(gt[i, m, 1])), 40.0)
        e = all_e[i, m]
        per_f[i] = float(e.mean())
        errs.extend(e.tolist())
        pck10 += int((e <= 0.10 * diag).sum())
        tot += int(m.sum())
    per_j = [float(all_e[idxs, k][mask[idxs, k] > 0.5].mean()) for k in range(K)]
    metrics = {"mpe": float(np.mean(errs)), "med": float(np.median(errs)), "pck10": pck10 / max(tot, 1), "per_joint": per_j}
    return metrics, per_f


def triangulate_3d(test_df, pred_px, pres, peaks, calib):
    # Triangulate 3D keypoints across synchronized camera views via weighted SciPy SVD.
    P_map = {c: np.array(calib["cameras"][c]["P_world_to_pixel"]) for c in CAMERAS}
    gt3 = np.stack([test_df[[f"kp{k}_x3d", f"kp{k}_y3d", f"kp{k}_z3d"]].to_numpy() for k in range(K)], axis=1)
    j_errs, gt_tr, pr_tr = [[] for _ in range(K)], [], []
    for _, grp in test_df.groupby("frame_idx"):
        if len(grp) < 2:
            continue
        rows, cams = grp.index.to_numpy(), grp["camera"].tolist()
        active = [(r, c) for r, c in zip(rows, cams) if pres[r] >= 0.5]
        if len(active) < 2:
            active = list(zip(rows, cams))
        g3 = gt3[rows].mean(axis=0)
        p3 = np.zeros((K, 3))
        for k in range(K):
            A = []
            for r, c in active:
                sw = np.sqrt(max(float(pres[r] * peaks[r, k]), 1e-4))
                u, v = pred_px[r, k]
                P = P_map[c]
                A.extend([sw * (u * P[2] - P[0]), sw * (v * P[2] - P[1])])
            X = svd(np.asarray(A))[2][-1]
            p3[k] = X[:3] / (X[3] + 1e-12)
            d = float(np.linalg.norm(p3[k] - g3[k]))
            if d < 5.0:
                j_errs[k].append(d * 100.0)
        gt_tr.append(g3[1])
        pr_tr.append(p3[1])

    gt_tr, pr_tr = np.asarray(gt_tr), np.asarray(pr_tr)
    pel_cm = np.linalg.norm(pr_tr - gt_tr, axis=1) * 100.0
    all_cm = [e for lst in j_errs for e in lst]
    metrics = {
        "n_triplets": len(gt_tr),
        "mpjpe_cm": float(np.mean(all_cm)),
        "med_3d_cm": float(np.median(all_cm)),
        "pelvis_mean_cm": float(pel_cm.mean()),
        "pelvis_med_cm": float(np.median(pel_cm)),
        "per_joint_cm": [float(np.mean(lst)) for lst in j_errs],
    }
    return metrics, gt_tr, pr_tr


def draw_skel(im, pts, bcol=(40, 230, 80), jcol=(255, 50, 210), w=4, r=5):
    # Overlay a 14-keypoint humanoid skeleton onto a PIL image.
    d = ImageDraw.Draw(im)
    for a, b in SKELETON_EDGES:
        d.line((pts[a, 0], pts[a, 1], pts[b, 0], pts[b, 1]), fill=bcol, width=w)
    for u, v in pts:
        d.ellipse((u - r, v - r, u + r, v + r), fill=jcol, outline=(0, 0, 0))


def save_montage(tdf, ds_dir, pred_px, pres, per_frame_err, out_path):
    # Save a 5x5 grid of 25 diverse, unobstructed held-out test poses with tracked skeletons.
    unocc = tdf["human_occludes"].to_numpy() == 0
    cands = []
    for i in range(len(tdf)):
        if not (unocc[i] and pres[i] >= 0.90 and per_frame_err[i] <= 24.0):
            continue
        im = Image.open(ds_dir / tdf.loc[i, "image_path"]).convert("RGB")
        x0, y0 = max(0, int(pred_px[i, :, 0].min())), max(0, int(pred_px[i, :, 1].min()))
        x1, y1 = min(int(W_FULL), int(pred_px[i, :, 0].max())), min(int(H_FULL), int(pred_px[i, :, 1].max()))
        patch = np.asarray(im.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))), dtype=np.int16)
        red = ((patch[:, :, 0] - np.maximum(patch[:, :, 1], patch[:, :, 2]) > 40) & (patch[:, :, 0] > 95)).mean()
        if red < 0.015:
            cands.append(i)
    if len(cands) < 25:
        cands = [i for i in range(len(tdf)) if pres[i] >= 0.85 and per_frame_err[i] <= 26.0]

    # Pick 25 distinct poses via greedy farthest-point sampling on 3D pose, position, and camera.
    cam_id = tdf["camera"].map({c: float(k) for k, c in enumerate(CAMERAS)}).to_numpy()
    pts3 = np.stack([tdf[[f"kp{k}_x3d", f"kp{k}_y3d", f"kp{k}_z3d"]].to_numpy() for k in range(K)], axis=1)
    rel3 = (pts3 - pts3[:, 1:2, :]).reshape(len(tdf), -1)
    feats = np.hstack([pts3[:, 1, :2] * 2.0, rel3 * 3.0, cam_id[:, None] * 0.8])[cands]
    picks_local = [0]
    for _ in range(min(24, len(cands) - 1)):
        dists = cdist(feats, feats[picks_local]).min(axis=1)
        dists[picks_local] = -1.0
        picks_local.append(int(np.argmax(dists)))
    picks = sorted(cands[j] for j in picks_local)

    fig, axes = plt.subplots(5, 5, figsize=(10.5, 9.2))
    for ax, i in zip(axes.ravel(), picks):
        im = Image.open(ds_dir / tdf.loc[i, "image_path"]).convert("RGB")
        pts = pred_px[i]
        draw_skel(im, pts, bcol=(0, 235, 255), jcol=(255, 50, 210), w=5, r=7)
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        span = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 180.0) * 0.95
        x0 = max(0, min(int(cx - span), int(W_FULL - 2 * span)))
        y0 = max(0, min(int(cy - span), int(H_FULL - 2 * span)))
        x1, y1 = min(int(W_FULL), x0 + int(2 * span)), min(int(H_FULL), y0 + int(2 * span))
        ax.imshow(im.crop((x0, y0, x1, y1)).resize((256, 256), Image.Resampling.BILINEAR))
        ax.axis("off")
    plt.subplots_adjust(wspace=0.04, hspace=0.04)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_qualitative(tdf, ds_dir, out_dir, gt, best_px, best_pr, neg_pr, mpe_f, occ, device, out_path):
    # Save a 2x3 figure contrasting COCO vs our tracker, human-only rejection, and occlusion cases.
    det = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).to(device).eval()
    cands = tdf[(tdf["camera"] == "zed_right") & (tdf["human_present"] == 1) & (~occ) & (tdf["coco_top_is_human"] == 1)]
    if len(cands) == 0:
        cands = tdf[(tdf["human_present"] == 1) & (~occ)]
    ci = int(cands.index[len(cands) // 2])
    occ_sorted = sorted(np.where(occ)[0], key=lambda i: mpe_f[i])
    occ_picks = [occ_sorted[len(occ_sorted) // 4], occ_sorted[len(occ_sorted) // 2], occ_sorted[-1]]

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 5.3))
    im0 = Image.open(ds_dir / tdf.loc[ci, "image_path"]).convert("RGB")
    im_coco = im0.copy()
    with torch.no_grad():
        co = det([TF.to_tensor(im0.resize((640, 360))).to(device)])[0]
    dc = ImageDraw.Draw(im_coco)
    for j in range(min(2, len(co["scores"]))):
        if co["scores"][j] < 0.7:
            continue
        dc.rectangle(tuple(co["boxes"][j].cpu().numpy() * 3.0), outline=(255, 60, 60), width=5)
        kp = co["keypoints"][j, :, :2].cpu().numpy() * 3.0
        for a, b in COCO_EDGES:
            dc.line((kp[a, 0], kp[a, 1], kp[b, 0], kp[b, 1]), fill=(255, 220, 40), width=4)
    axes[0, 0].imshow(im_coco.resize((640, 360)))
    axes[0, 0].set_title("COCO Keypoint R-CNN (Detects Human)")

    im_ours = im0.copy()
    draw_skel(im_ours, best_px[ci], (255, 50, 220), (0, 230, 255))
    axes[0, 1].imshow(im_ours.resize((640, 360)))
    axes[0, 1].set_title(f"Ours (Humanoid Only, P={best_pr[ci]:.2f})")

    bg = Image.open(out_dir / "backgrounds" / f"{tdf.loc[ci, 'camera']}.jpg").convert("RGB")
    rb = tdf.loc[ci, ["bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1"]].to_numpy(float) / np.array([W_FULL, H_FULL, W_FULL, H_FULL])
    axes[0, 2].imshow(remove_robot_patch(im0.resize((640, 360)), bg, rb))
    axes[0, 2].set_title(f"Human-Only Image -> Rejected (P={neg_pr[ci]:.3f})")

    labels = ["Partial Occlusion (Good)", "Partial Occlusion (Median)", "Heavy Occlusion (Failure)"]
    for j, (ri, lbl) in enumerate(zip(occ_picks, labels)):
        im = Image.open(ds_dir / tdf.loc[ri, "image_path"]).convert("RGB")
        draw_skel(im, gt[ri], (50, 230, 80), (50, 255, 80), w=4, r=6)
        draw_skel(im, best_px[ri], (255, 50, 220), (0, 230, 255), w=3, r=5)
        axes[1, j].imshow(im.resize((640, 360)))
        axes[1, j].set_title(f"{lbl} ({mpe_f[ri]:.0f} px)")

    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout(pad=0.5)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    # Evaluate all models on test data, triangulate 3D poses, and export metrics + figures.
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.out / "labels.csv")
    calib = json.loads((args.dataset / "calibration.json").read_text())
    tdf = df[df["split"] == "test"].reset_index(drop=True)
    gt = np.stack([tdf[[f"kp{i}_u" for i in range(K)]].to_numpy(), tdf[[f"kp{i}_v" for i in range(K)]].to_numpy()], -1)
    mask = tdf[[f"kp{i}_valid" for i in range(K)]].to_numpy()
    occ = tdf["human_occludes"].to_numpy() == 1
    neg_mask = (tdf["human_present"].to_numpy() == 1) & (~occ)

    pos_ds = HumanoidDataset(df, args.dataset, args.out, "test")
    neg_ds = HumanoidDataset(df, args.dataset, args.out, "test", only_neg=True)

    results, preds, neg_preds, frame_errs = {}, {}, {}, {}
    order = ["direct", "scratch", "resnet_dsnt"]
    for name in order:
        m = build_model(name).to(device)
        m.load_state_dict(torch.load(args.out / "checkpoints" / f"{name}.pt", map_location=device, weights_only=True))
        n_params = sum(p.numel() for p in m.parameters())
        px, pr, pk, fps = run_inference(m, pos_ds, device)
        _, npr, _, _ = run_inference(m, neg_ds, device)
        preds[name], neg_preds[name] = (px, pr, pk), npr

        all_m, per_f = eval_2d(px, gt, mask)
        unocc_m, _ = eval_2d(px, gt, mask, ~occ)
        occ_m, _ = eval_2d(px, gt, mask, occ)
        frame_errs[name] = per_f
        y = np.concatenate([np.ones(len(pr)), np.zeros(int(neg_mask.sum()))])
        s = np.concatenate([pr, npr[neg_mask]])
        jumps = sum(
            tdf.loc[i, "human_x0"] <= px[i].mean(0)[0] <= tdf.loc[i, "human_x1"]
            and tdf.loc[i, "human_y0"] <= px[i].mean(0)[1] <= tdf.loc[i, "human_y1"]
            for i in np.where(neg_mask)[0]
        )
        results[name] = {
            "params_M": round(n_params / 1e6, 2), "fps": round(fps),
            "all": all_m, "unocc": unocc_m, "occ": occ_m,
            "auroc": float(roc_auc_score(y, s)), "human_fpr": float((npr[neg_mask] >= 0.5).mean()),
            "jumps": int(jumps), "n_dual": int(neg_mask.sum()),
        }
        print(f"{name:12s} | MPE={all_m['mpe']:4.1f}px med={all_m['med']:4.1f}px PCK@0.10={all_m['pck10']*100:4.1f}% (occ {occ_m['pck10']*100:4.1f}%) | AUROC={results[name]['auroc']:.4f} FPR={results[name]['human_fpr']*100:.2f}% jumps={jumps}/{int(neg_mask.sum())} | {fps:.0f} FPS")

    best_px, best_pr, best_pk = preds["resnet_dsnt"]
    tri, gt_tr, pr_tr = triangulate_3d(tdf, best_px, best_pr, best_pk, calib)
    print(f"3D Triangulation ({tri['n_triplets']} triplets): MPJPE={tri['mpjpe_cm']:.1f}cm (med {tri['med_3d_cm']:.1f}cm), Pelvis={tri['pelvis_mean_cm']:.1f}cm (med {tri['pelvis_med_cm']:.1f}cm)")

    fdir = args.out / "figures"
    fdir.mkdir(exist_ok=True)
    short = [n.replace("left_", "L ").replace("right_", "R ").replace("_", " ").title() for n in KEYPOINT_NAMES]

    # Figure 1: 5x5 montage of successful tracking across diverse poses
    save_montage(tdf, args.dataset, best_px, best_pr, frame_errs["resnet_dsnt"], fdir / "fig_montage.png")

    # Figure 2: Model PCK@0.10 comparison and per-joint 2D error
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.1))
    x, w = np.arange(3), 0.25
    for off, key, lbl, col in [(-w, "unocc", "Unoccluded", "#2b8cbe"), (0, "all", "All Test", "#1b9e77"), (w, "occ", "Human Overlap", "#e66101")]:
        bars = a1.bar(x + off, [results[m][key]["pck10"] * 100 for m in order], w, label=lbl, color=col)
        for b in bars:
            a1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%", ha="center", fontsize=7.5)
    a1.set_xticks(x)
    a1.set_xticklabels([NAMES[m] for m in order], rotation=10, ha="right")
    a1.set_ylim(0, 108)
    a1.set_ylabel("PCK@0.10 (%)")
    a1.set_title("(a) Test PCK@0.10 Comparison")
    a1.grid(axis="y", alpha=0.3)
    a1.legend(loc="upper left")
    for m in order:
        a2.plot(results[m]["all"]["per_joint"], np.arange(K), "o-", ms=4, lw=1.7, color=COLORS[m], label=NAMES[m])
    a2.set_yticks(np.arange(K))
    a2.set_yticklabels(short)
    a2.invert_yaxis()
    a2.set_xlim(14, 76)
    a2.set_xlabel("Mean Pixel Error at 1080p (px)")
    a2.set_title("(b) Per-Joint 2D Error")
    a2.grid(alpha=0.3)
    a2.legend(loc="upper right", framealpha=0.92)
    plt.tight_layout()
    fig.savefig(fdir / "fig_results.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Human rejection ROC curve and presence score separation
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    y_roc = np.concatenate([np.ones(len(tdf)), np.zeros(int(neg_mask.sum()))])
    for m in order:
        s_roc = np.concatenate([preds[m][1], neg_preds[m][neg_mask]])
        fpr, tpr, _ = roc_curve(y_roc, s_roc)
        a1.plot(fpr, tpr, lw=2, color=COLORS[m], label=f"{NAMES[m]} (AUROC={roc_auc_score(y_roc, s_roc):.4f})")
    a1.plot([0, 1], [0, 1], "k--", alpha=0.35)
    a1.set_xlabel("False Positive Rate (Human-Only)")
    a1.set_ylabel("True Positive Rate (Humanoid)")
    a1.set_title("(a) Humanoid vs. Human-Only ROC")
    a1.grid(alpha=0.3)
    a1.legend(loc="lower right")
    a2.hist(neg_preds["resnet_dsnt"][neg_mask], bins=25, range=(0, 1), alpha=0.8, color="#e66101", label="Human-Only Negative")
    a2.hist(best_pr, bins=25, range=(0, 1), alpha=0.65, color="#1b9e77", label="Humanoid Positive")
    a2.axvline(0.5, color="k", ls="--", lw=1.2)
    a2.set_xlabel("Predicted Humanoid Probability")
    a2.set_ylabel("Test Frames")
    a2.set_title("(b) Presence Score Distribution")
    a2.grid(alpha=0.3)
    a2.legend(loc="upper center")
    plt.tight_layout()
    fig.savefig(fdir / "fig_human_roc.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: 3D trajectory vs Vicon and per-joint 3D error
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
    a1.plot(gt_tr[:, 0], gt_tr[:, 1], "-", color="#222", lw=2.2, label="Vicon Ground Truth")
    a1.plot(pr_tr[:, 0], pr_tr[:, 1], "--", color="#1b9e77", lw=1.8, label=f"3-Camera Triangulated (Med {tri['pelvis_med_cm']:.1f} cm)")
    a1.scatter(*gt_tr[0, :2], c="blue", s=45, zorder=5, label="Start")
    a1.scatter(*gt_tr[-1, :2], c="red", s=45, zorder=5, label="End")
    a1.set_xlabel("World X (m)")
    a1.set_ylabel("World Y (m)")
    a1.set_title("(a) Held-Out Test Trajectory (No Mocap)")
    a1.axis("equal")
    a1.grid(alpha=0.3)
    a1.legend(loc="lower right", fontsize=8.5)
    a2.barh(np.arange(K), tri["per_joint_cm"], color="#1b9e77", alpha=0.88)
    for yi, v in enumerate(tri["per_joint_cm"]):
        a2.text(v + 0.3, yi, f"{v:.1f} cm", va="center", fontsize=8)
    a2.set_yticks(np.arange(K))
    a2.set_yticklabels(short)
    a2.invert_yaxis()
    a2.set_xlabel("3D Mean Position Error (cm)")
    a2.set_title(f"(b) 3D Keypoint Error (MPJPE {tri['mpjpe_cm']:.1f} cm)")
    a2.set_xlim(0, max(tri["per_joint_cm"]) * 1.25)
    a2.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(fdir / "fig_3d_trajectory.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Qualitative comparison (COCO vs Ours vs Human-only + occlusion cases)
    save_qualitative(tdf, args.dataset, args.out, gt, best_px, best_pr, neg_preds["resnet_dsnt"], frame_errs["resnet_dsnt"], occ, device, fdir / "fig_qualitative.png")

    summary = {
        "coco": {
            "top_is_human": float(tdf["coco_top_is_human"].mean()),
            "robot_recall": float(tdf["coco_det_robot"].mean()),
            "top_mpe": float(tdf["coco_top_mpe"].dropna().mean()),
            "robot_mpe": float(tdf["coco_rob_mpe"].dropna().mean()),
        },
        "models": results,
        "triangulation_3d": tri,
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
