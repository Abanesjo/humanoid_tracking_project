# Dataset and training loop for the three humanoid tracking models.

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from models import build_model, compute_loss
from prepare_data import CAMERAS, FLIP_PAIRS, H_FULL, IN_H, IN_W, KEYPOINTS, W_FULL

K = len(KEYPOINTS)
TO_TENSOR_NORM = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
COLOR_JITTER = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)


def remove_robot_patch(img, bg, box):
    # Blend the robot bounding box into the room background to create a human-only negative.
    w, h = img.size
    a = np.asarray(img, dtype=np.float32)
    b = np.asarray(bg.resize((w, h)), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.float32)
    x0, y0 = max(0, int((box[0] - 0.04) * w)), max(0, int((box[1] - 0.04) * h))
    x1, y1 = min(w, int((box[2] + 0.04) * w)), min(h, int((box[3] + 0.04) * h))
    mask[y0:y1, x0:x1] = 1.0
    alpha = gaussian_filter(mask, sigma=3.0)[..., None]
    return Image.fromarray(np.clip(a * (1.0 - alpha) + b * alpha, 0, 255).astype(np.uint8))


class HumanoidDataset(Dataset):
    # PyTorch dataset with geometric/occlusion augmentations and synthetic human-only negatives.
    def __init__(self, df, ds_dir, out_dir, split="train", augment=False, neg_prob=0.0, only_neg=False):
        # Filter split rows, load room backgrounds, and normalize keypoint coordinates.
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.ds_dir, self.img_dir = Path(ds_dir), Path(out_dir) / "images"
        self.augment, self.neg_prob, self.only_neg = augment, neg_prob, only_neg
        self.rng = np.random.default_rng(42)
        self.bgs = {c: Image.open(Path(out_dir) / "backgrounds" / f"{c}.jpg").convert("RGB") for c in CAMERAS}

        self.paths = self.df["image_path"].tolist()
        self.cams = self.df["camera"].tolist()
        self.u = self.df[[f"kp{i}_u" for i in range(K)]].to_numpy(np.float32) / W_FULL
        self.v = self.df[[f"kp{i}_v" for i in range(K)]].to_numpy(np.float32) / H_FULL
        self.valid = self.df[[f"kp{i}_valid" for i in range(K)]].to_numpy(np.float32)
        scale = np.array([W_FULL, H_FULL, W_FULL, H_FULL], np.float32)
        self.rbox = self.df[["bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1"]].to_numpy(np.float32) / scale
        self.hbox = self.df[["human_x0", "human_y0", "human_x1", "human_y1"]].to_numpy(np.float32) / scale
        self.neg_pool = self.df[(self.df["human_present"] == 1) & (self.df["human_occludes"] == 0)].index.to_numpy()

    def __len__(self):
        # Return number of samples in this split.
        return len(self.df)

    def _load(self, idx):
        # Load the pre-resized 512x288 image (or resize from the raw dataset if absent).
        p = self.img_dir / self.paths[idx]
        if p.is_file():
            return Image.open(p).convert("RGB")
        return Image.open(self.ds_dir / self.paths[idx]).convert("RGB").resize((IN_W, IN_H), Image.Resampling.BILINEAR)

    def _affine(self, im, coords, mask):
        # Apply random scale and translation via torchvision and update keypoint coordinates.
        s = float(self.rng.uniform(0.86, 1.14))
        tx, ty = int(self.rng.uniform(-0.07, 0.07) * IN_W), int(self.rng.uniform(-0.07, 0.07) * IN_H)
        im = TF.affine(im, angle=0.0, translate=[tx, ty], scale=s, shear=[0.0, 0.0], interpolation=T.InterpolationMode.BILINEAR)
        c = coords.copy()
        c[:, 0] = s * (c[:, 0] - 0.5) + 0.5 + tx / IN_W
        c[:, 1] = s * (c[:, 1] - 0.5) + 0.5 + ty / IN_H
        ok = (c[:, 0] >= 0) & (c[:, 0] <= 1) & (c[:, 1] >= 0) & (c[:, 1] <= 1)
        return im, np.clip(c, 0, 1), mask * ok.astype(np.float32)

    def _occlude(self, im, coords, mask):
        # Paste a cropped human patch or solid block over part of the robot.
        vis = mask > 0.5
        if vis.sum() < 4:
            return im
        x0, x1 = coords[vis, 0].min() * IN_W, coords[vis, 0].max() * IN_W
        y0, y1 = coords[vis, 1].min() * IN_H, coords[vis, 1].max() * IN_H
        bw, bh = max(x1 - x0, 16.0), max(y1 - y0, 24.0)
        ow = int(np.clip(bw * self.rng.uniform(0.30, 0.70), 10, IN_W // 3))
        oh = int(np.clip(bh * self.rng.uniform(0.25, 0.65), 14, IN_H // 2))
        px = int(np.clip(self.rng.uniform(x0 - 0.1 * bw, x1 - 0.4 * ow), 0, IN_W - ow))
        py = int(np.clip(self.rng.uniform(y0 - 0.1 * bh, y1 - 0.4 * oh), 0, IN_H - oh))
        im = im.copy()
        if len(self.neg_pool) > 0 and self.rng.random() < 0.6:
            hi = int(self.rng.choice(self.neg_pool))
            hb = self.hbox[hi]
            hx0, hy0 = max(0, int(hb[0] * IN_W)), max(0, int(hb[1] * IN_H))
            hx1, hy1 = min(IN_W, int(hb[2] * IN_W)), min(IN_H, int(hb[3] * IN_H))
            if hx1 - hx0 >= 12 and hy1 - hy0 >= 16:
                im.paste(self._load(hi).crop((hx0, hy0, hx1, hy1)).resize((ow, oh)), (px, py))
                return im
        color = tuple(int(c) for c in self.rng.integers(30, 200, size=3))
        im.paste(color, (px, py, px + ow, py + oh))
        return im

    def __getitem__(self, idx):
        # Return normalized image tensor, keypoint targets, visibility mask, and presence label.
        if self.only_neg or (self.augment and self.rng.random() < self.neg_prob):
            if len(self.neg_pool) > 0 and (self.only_neg or self.rng.random() < 0.85):
                si = idx if self.only_neg else int(self.rng.choice(self.neg_pool))
                im = remove_robot_patch(self._load(si), self.bgs[self.cams[si]], self.rbox[si])
            else:
                im = self.bgs[self.cams[idx]].copy()
            coords, mask = np.zeros((K, 2), np.float32), np.zeros(K, np.float32)
            if self.augment:
                if self.rng.random() < 0.5:
                    im = TF.hflip(im)
                im, _, _ = self._affine(im, coords, mask)
                im = COLOR_JITTER(im)
            return TO_TENSOR_NORM(im), torch.from_numpy(coords), torch.from_numpy(mask), torch.tensor(0.0)

        im = self._load(idx)
        coords = np.stack([self.u[idx], self.v[idx]], axis=-1).copy()
        mask = self.valid[idx].copy()
        if self.augment:
            if self.rng.random() < 0.5:
                im = TF.hflip(im)
                coords[:, 0] = 1.0 - coords[:, 0]
                for a, b in FLIP_PAIRS:
                    coords[[a, b]] = coords[[b, a]]
                    mask[[a, b]] = mask[[b, a]]
            im, coords, mask = self._affine(im, coords, mask)
            if self.rng.random() < 0.35:
                im = self._occlude(im, coords, mask)
            im = COLOR_JITTER(im)
        return TO_TENSOR_NORM(im), torch.from_numpy(coords), torch.from_numpy(mask), torch.tensor(1.0)


def seed_worker(_):
    # Give each DataLoader worker a unique NumPy RNG seed.
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % (2**32))


@torch.no_grad()
def val_mpe(model, loader, device):
    # Compute mean 1080p keypoint pixel error on the validation split.
    model.eval()
    errs = []
    scale = np.array([W_FULL, H_FULL])
    for imgs, tgt, mask, _ in loader:
        pred = model(imgs.to(device))["coords"].cpu().numpy() * scale
        gt = tgt.numpy() * scale
        m = mask.numpy() > 0.5
        errs.append(np.linalg.norm(pred - gt, axis=-1)[m])
    return float(np.concatenate(errs).mean())


def main():
    # Train all three architectures with AdamW + cosine decay and save best checkpoints.
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    df = pd.read_csv(args.out / "labels.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = args.out / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    for name, lr in [("direct", 5e-4), ("scratch", 1e-3), ("resnet_dsnt", 1e-3)]:
        np.random.seed(42)
        torch.manual_seed(42)
        tr_ds = HumanoidDataset(df, args.dataset, args.out, "train", augment=True, neg_prob=0.18)
        va_ds = HumanoidDataset(df, args.dataset, args.out, "val")
        tr_ld = DataLoader(tr_ds, args.batch_size, shuffle=True, num_workers=6, drop_last=True, worker_init_fn=seed_worker)
        va_ld = DataLoader(va_ds, args.batch_size, shuffle=False, num_workers=6)

        model = build_model(name).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=lr * 0.02)

        best_mpe = float("inf")
        for ep in range(1, args.epochs + 1):
            model.train()
            for imgs, tgt, mask, has_r in tr_ld:
                opt.zero_grad()
                loss = compute_loss(model(imgs.to(device)), tgt.to(device), mask.to(device), has_r.to(device))
                loss.backward()
                opt.step()
            sched.step()
            mpe = val_mpe(model, va_ld, device)
            if mpe < best_mpe:
                best_mpe = mpe
                torch.save(model.state_dict(), ckpt_dir / f"{name}.pt")
            if ep == 1 or ep % 5 == 0 or ep == args.epochs:
                print(f"[{name}] ep {ep:02d}/{args.epochs} val_mpe={mpe:.1f}px")


if __name__ == "__main__":
    main()
