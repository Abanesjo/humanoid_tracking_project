# Keypoint detection models: DirectRegressionNet, ScratchHeatmapNet, ResNetHeatmapNet.
# Uses torchvision ResNet-18: https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
# Heatmap decoder / DSNT concepts: Xiao et al. (ECCV 2018), Nibali et al. (arXiv:1801.07372).

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


def conv_block(c_in, c_out):
    # Two 3x3 Conv-BatchNorm-ReLU layers for feature extraction.
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


def up_block(c_in, c_out):
    # Transposed convolution block that upsamples feature maps by 2x.
    return nn.Sequential(
        nn.ConvTranspose2d(c_in, c_out, 4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class DSNT(nn.Module):
    # Differentiable spatial soft-argmax layer converting heatmaps to (x, y) coordinates.
    def __init__(self, h, w):
        # Register normalized horizontal and vertical coordinate grids.
        super().__init__()
        self.register_buffer("gx", torch.linspace(0.5 / w, 1.0 - 0.5 / w, w).view(1, 1, 1, w))
        self.register_buffer("gy", torch.linspace(0.5 / h, 1.0 - 0.5 / h, h).view(1, 1, h, 1))

    def forward(self, logits):
        # Apply spatial softmax and return expected coordinates alongside probability maps.
        b, k, h, w = logits.shape
        probs = F.softmax(logits.view(b, k, -1), dim=-1).view(b, k, h, w)
        coords = torch.stack([(probs * self.gx).sum((2, 3)), (probs * self.gy).sum((2, 3))], dim=-1)
        return coords, probs


class DirectRegressionNet(nn.Module):
    # Pretrained ResNet-18 baseline regressing 2D keypoint coordinates directly via MLP.
    def __init__(self, num_kps=14):
        # Build ResNet-18 backbone with coordinate regression and presence heads.
        super().__init__()
        bb = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.enc = nn.Sequential(*list(bb.children())[:-1])
        self.head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(256, num_kps * 2))
        self.pres = nn.Sequential(nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Linear(128, 1))
        self.num_kps = num_kps

    def forward(self, x):
        # Predict normalized keypoint coordinates and robot presence logit.
        f = self.enc(x).flatten(1)
        return {"coords": torch.sigmoid(self.head(f)).view(-1, self.num_kps, 2), "pres": self.pres(f).squeeze(-1)}


class ScratchHeatmapNet(nn.Module):
    # Lightweight U-Net + DSNT model trained from scratch without ImageNet weights.
    def __init__(self, num_kps=14, h=288, w=512):
        # Initialize 5-stage CNN encoder, skip-connected decoder, DSNT, and presence head.
        super().__init__()
        self.e1, self.e2, self.e3 = conv_block(3, 32), conv_block(32, 64), conv_block(64, 128)
        self.e4, self.e5 = conv_block(128, 256), conv_block(256, 256)
        self.pool = nn.MaxPool2d(2)
        self.u4, self.d4 = up_block(256, 128), conv_block(384, 128)
        self.u3, self.d3 = up_block(128, 64), conv_block(192, 64)
        self.hm = nn.Conv2d(64, num_kps, 1)
        self.dsnt = DSNT(h // 4, w // 4)
        self.pres = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))

    def forward(self, x):
        # Encode image, upsample to quarter-resolution heatmaps, and extract keypoints.
        c1 = self.e1(x)
        c2 = self.e2(self.pool(c1))
        c3 = self.e3(self.pool(c2))
        c4 = self.e4(self.pool(c3))
        c5 = self.e5(self.pool(c4))
        d4 = self.d4(torch.cat([self.u4(c5), c4], 1))
        d3 = self.d3(torch.cat([self.u3(d4), c3], 1))
        coords, probs = self.dsnt(self.hm(d3))
        return {"coords": coords, "heatmaps": probs, "pres": self.pres(c5).squeeze(-1)}


class ResNetHeatmapNet(nn.Module):
    # Pretrained ResNet-18 encoder with skip-connected heatmap decoder and DSNT head.
    def __init__(self, num_kps=14, h=288, w=512):
        # Build pretrained ResNet-18 encoder, 3-stage upsampling decoder, and presence head.
        super().__init__()
        bb = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.l1, self.l2, self.l3, self.l4 = bb.layer1, bb.layer2, bb.layer3, bb.layer4
        self.u3, self.f3 = up_block(512, 256), conv_block(512, 256)
        self.u2, self.f2 = up_block(256, 128), conv_block(256, 128)
        self.u1, self.f1 = up_block(128, 64), conv_block(128, 64)
        self.hm = nn.Conv2d(64, num_kps, 1)
        self.dsnt = DSNT(h // 4, w // 4)
        self.pres = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x):
        # Extract multi-scale ResNet features, decode heatmaps, and predict coordinates + presence.
        f1 = self.l1(self.stem(x))
        f2 = self.l2(f1)
        f3 = self.l3(f2)
        f4 = self.l4(f3)
        x = self.f3(torch.cat([self.u3(f4), f3], 1))
        x = self.f2(torch.cat([self.u2(x), f2], 1))
        x = self.f1(torch.cat([self.u1(x), f1], 1))
        coords, probs = self.dsnt(self.hm(x))
        return {"coords": coords, "heatmaps": probs, "pres": self.pres(f4).squeeze(-1)}


def build_model(name):
    # Instantiate one of the three compared model architectures by name.
    return {"direct": DirectRegressionNet, "scratch": ScratchHeatmapNet, "resnet_dsnt": ResNetHeatmapNet}[name]()


def compute_loss(out, tgt, mask, has_robot, hm_w=0.015, pres_w=0.25, sigma=1.5):
    # Compute presence BCE loss, visible keypoint Smooth-L1 loss, and Gaussian KL regularization.
    loss = pres_w * F.binary_cross_entropy_with_logits(out["pres"], has_robot)
    pos = has_robot > 0.5
    if pos.any():
        m = mask[pos].unsqueeze(-1)
        coord_loss = (F.smooth_l1_loss(out["coords"][pos], tgt[pos], beta=0.002, reduction="none") * m).sum() / (m.sum() * 2 + 1e-6)
        loss = loss + coord_loss
        if "heatmaps" in out:
            probs = out["heatmaps"][pos].clamp(min=1e-8)
            _, k, h, w = probs.shape
            xs = torch.linspace(0.5 / w, 1.0 - 0.5 / w, w, device=probs.device).view(1, 1, 1, w)
            ys = torch.linspace(0.5 / h, 1.0 - 0.5 / h, h, device=probs.device).view(1, 1, h, 1)
            dx = (xs - tgt[pos, :, 0].view(-1, k, 1, 1)) * w
            dy = (ys - tgt[pos, :, 1].view(-1, k, 1, 1)) * h
            g = torch.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
            g = (g / (g.sum((2, 3), keepdim=True) + 1e-8)).clamp(min=1e-8)
            kl = F.kl_div(probs.log(), g, reduction="none").sum((2, 3)) * mask[pos]
            loss = loss + hm_w * kl.sum() / (mask[pos].sum() + 1e-6)
    return loss
