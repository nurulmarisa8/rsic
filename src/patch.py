"""Differentiable Adversarial Patch placement (100x100 tensor) with full EoT & ablations."""

from __future__ import annotations

import io
import math
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def total_variation_loss(patch: torch.Tensor) -> torch.Tensor:
    """Compute spatial smoothness (Total Variation) penalty for a [1, 3, H, W] patch."""
    tv_h = torch.abs(patch[:, :, 1:, :] - patch[:, :, :-1, :]).mean()
    tv_w = torch.abs(patch[:, :, :, 1:] - patch[:, :, :, :-1]).mean()
    return tv_h + tv_w


def _gaussian_kernel2d(
    kernel_size: int = 5, sigma: float = 1.0, device: torch.device | None = None
) -> torch.Tensor:
    """Create a normalized 2D Gaussian blur kernel [3, 1, K, K] for depthwise conv2d."""
    coords = torch.arange(kernel_size, dtype=torch.float32, device=device) - (
        kernel_size - 1
    ) / 2.0
    g1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    kernel = g2d.view(1, 1, kernel_size, kernel_size).repeat(3, 1, 1, 1)
    return kernel


def apply_differentiable_blur(
    img_or_patch: torch.Tensor, kernel_size: int = 5, sigma: float = 1.0
) -> torch.Tensor:
    """Apply differentiable 2D Gaussian blur to a [B, 3, H, W] tensor."""
    kernel = _gaussian_kernel2d(kernel_size, sigma, device=img_or_patch.device).to(
        img_or_patch.dtype
    )
    pad = kernel_size // 2
    padded = F.pad(img_or_patch, (pad, pad, pad, pad), mode="reflect")
    return F.conv2d(padded, kernel, groups=3)


def apply_jpeg_compression_batch(
    images: torch.Tensor, quality: int = 75
) -> torch.Tensor:
    """Simulate JPEG compression on a [B, 3, H, W] float tensor in [0, 1] (eval only)."""
    out = []
    for b in range(images.shape[0]):
        arr = (
            images[b].detach().clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy() * 255.0
        ).round().astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        reloaded = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
        out.append(torch.from_numpy(reloaded).permute(2, 0, 1).to(images.device))
    return torch.stack(out, dim=0)


class AdversarialPatchApplier(nn.Module):
    """Applies a 100x100 learnable RGB patch differentiably onto pedestrian torsos."""

    def __init__(
        self,
        patch_size: int = 100,
        mode: Literal["proportional", "fixed"] = "proportional",
        scale_factor: float = 0.25,
        torso_y_ratio: float = 0.36,
        max_w_ratio: float = 0.78,
        max_h_ratio: float = 0.48,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.mode = mode
        self.scale_factor = scale_factor
        self.torso_y_ratio = torso_y_ratio
        self.max_w_ratio = max_w_ratio
        self.max_h_ratio = max_h_ratio

    def _augment_patch(
        self,
        patch: torch.Tensor,
        augment: bool,
        color_jitter: bool = False,
        blur_prob: float = 0.0,
        noise_std: float = 0.0,
        rng: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Apply differentiable color, blur, and noise EoT transformations."""
        out = patch.clamp(0.0, 1.0)
        device = out.device

        if augment or color_jitter:
            c_val = float(torch.empty(1).uniform_(0.78, 1.22, generator=rng))
            b_val = float(torch.empty(1).uniform_(-0.12, 0.12, generator=rng))
            out = out * c_val + b_val

        if augment:
            if float(torch.rand(1, generator=rng)) < 0.45:
                sigma = float(torch.empty(1).uniform_(0.5, 1.3, generator=rng))
                out = apply_differentiable_blur(out, kernel_size=5, sigma=sigma)
            std = float(torch.empty(1).uniform_(0.0, 0.035, generator=rng))
            out = out + torch.randn_like(out) * std
        else:
            if blur_prob > 0.0 and float(torch.rand(1, generator=rng)) < blur_prob:
                out = apply_differentiable_blur(out, kernel_size=5, sigma=1.1)
            if noise_std > 0.0:
                out = out + torch.randn_like(out) * noise_std

        return out.clamp(0.0, 1.0)

    def _compute_patch_side(self, bw: float, bh: float) -> float:
        """Determine rendered patch width/height in target image coordinates."""
        if self.mode == "fixed":
            return float(self.patch_size)
        diag = math.hypot(bw, bh)
        raw_side = self.scale_factor * diag
        max_side = max(12.0, min(self.max_w_ratio * bw, self.max_h_ratio * bh))
        return max(10.0, min(raw_side, max_side))

    def compute_patch_rects(self, boxes: np.ndarray) -> np.ndarray:
        """Return nominal [N, 4] xyxy pixel rects of patches placed on each person box."""
        rects = []
        for xmin, ymin, xmax, ymax in boxes:
            bw = float(xmax - xmin)
            bh = float(ymax - ymin)
            if bw < 6 or bh < 10:
                continue
            side = self._compute_patch_side(bw, bh)
            cx = 0.5 * (xmin + xmax)
            cy = ymin + self.torso_y_ratio * bh
            half = 0.5 * side
            rects.append([cx - half, cy - half, cx + half, cy + half])
        return np.array(rects, dtype=np.float32) if rects else np.zeros((0, 4), dtype=np.float32)

    def _place_single_patch(
        self,
        patch_4d: torch.Tensor,
        img_h: int,
        img_w: int,
        cx: float,
        cy: float,
        side_px: float,
        angle_rad: float,
        persp_kx: float = 0.0,
        persp_ky: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Warp the patch onto an image canvas via differentiable affine+perspective grid."""
        device = patch_4d.device
        cx_norm = (2.0 * cx / max(img_w - 1, 1)) - 1.0
        cy_norm = (2.0 * cy / max(img_h - 1, 1)) - 1.0

        sx = side_px / max(img_w, 1)
        sy = side_px / max(img_h, 1)

        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        inv_sx = 1.0 / max(sx, 1e-6)
        inv_sy = 1.0 / max(sy, 1e-6)

        a11 = cos_a * inv_sx
        a12 = sin_a * inv_sy
        a21 = -sin_a * inv_sx
        a22 = cos_a * inv_sy

        tx = -(a11 * cx_norm + a12 * cy_norm)
        ty = -(a21 * cx_norm + a22 * cy_norm)

        theta = torch.tensor(
            [[[a11, a12, tx], [a21, a22, ty]]],
            dtype=patch_4d.dtype,
            device=device,
        )
        grid = F.affine_grid(theta, size=[1, 3, img_h, img_w], align_corners=False)

        if abs(persp_kx) > 1e-6 or abs(persp_ky) > 1e-6:
            u = grid[..., 0]
            v = grid[..., 1]
            denom = (1.0 + persp_kx * u + persp_ky * v).clamp(min=0.35)
            grid = torch.stack([u / denom, v / denom], dim=-1)

        mask_ones = torch.ones(
            1, 1, self.patch_size, self.patch_size, dtype=patch_4d.dtype, device=device
        )
        warped_patch = F.grid_sample(
            patch_4d, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        warped_mask = F.grid_sample(
            mask_ones, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        warped_mask = (warped_mask > 0.5).to(patch_4d.dtype)
        return warped_patch.squeeze(0), warped_mask.squeeze(0)

    def forward(
        self,
        images: torch.Tensor,
        patch: torch.Tensor,
        boxes_list: List[torch.Tensor],
        augment: bool = True,
        perturb: Optional[Dict[str, float]] = None,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Paste the 100x100 adversarial patch onto every pedestrian box in the batch."""
        batch_size, _, img_h, img_w = images.shape
        rng = torch.Generator().manual_seed(seed) if seed is not None else None
        p_cfg = perturb or {}
        patched_batch = []

        for b in range(batch_size):
            img = images[b]
            boxes = boxes_list[b]
            if len(boxes) == 0:
                patched_batch.append(img)
                continue

            canvas = img
            for box in boxes:
                xmin, ymin, xmax, ymax = [float(v) for v in box]
                bw = xmax - xmin
                bh = ymax - ymin
                if bw < 6 or bh < 10:
                    continue

                side_px = self._compute_patch_side(bw, bh)
                cx = 0.5 * (xmin + xmax)
                cy = ymin + self.torso_y_ratio * bh
                angle_rad = 0.0
                persp_kx = 0.0
                persp_ky = 0.0

                if augment:
                    side_px *= float(torch.empty(1).uniform_(0.80, 1.20, generator=rng))
                    cx += float(torch.empty(1).uniform_(-0.12, 0.12, generator=rng)) * bw
                    cy += float(torch.empty(1).uniform_(-0.10, 0.10, generator=rng)) * bh
                    angle_deg = float(torch.empty(1).uniform_(-20.0, 20.0, generator=rng))
                    angle_rad = math.radians(angle_deg)
                    persp_kx = float(torch.empty(1).uniform_(-0.14, 0.14, generator=rng))
                    persp_ky = float(torch.empty(1).uniform_(-0.14, 0.14, generator=rng))
                elif p_cfg:
                    if p_cfg.get("scale_jitter", 0.0) > 0.0:
                        sj = p_cfg["scale_jitter"]
                        side_px *= float(torch.empty(1).uniform_(1.0 - sj, 1.0 + sj, generator=rng))
                    if p_cfg.get("shift_ratio", 0.0) > 0.0:
                        sr = p_cfg["shift_ratio"]
                        cx += float(torch.empty(1).uniform_(-sr, sr, generator=rng)) * bw
                        cy += float(torch.empty(1).uniform_(-sr, sr, generator=rng)) * bh
                    if p_cfg.get("rot_deg", 0.0) > 0.0:
                        rd = p_cfg["rot_deg"]
                        angle_rad = math.radians(
                            float(torch.empty(1).uniform_(-rd, rd, generator=rng))
                        )
                    if p_cfg.get("persp", 0.0) > 0.0:
                        ps = p_cfg["persp"]
                        persp_kx = float(torch.empty(1).uniform_(-ps, ps, generator=rng))
                        persp_ky = float(torch.empty(1).uniform_(-ps, ps, generator=rng))

                patch_aug = self._augment_patch(
                    patch,
                    augment=augment,
                    color_jitter=bool(p_cfg.get("brightness_contrast", 0.0) > 0.0),
                    blur_prob=float(p_cfg.get("blur_prob", 0.0)),
                    noise_std=float(p_cfg.get("noise_std", 0.0)),
                    rng=rng,
                )
                warped_patch, warped_mask = self._place_single_patch(
                    patch_aug,
                    img_h,
                    img_w,
                    cx,
                    cy,
                    side_px,
                    angle_rad,
                    persp_kx=persp_kx,
                    persp_ky=persp_ky,
                )
                canvas = canvas * (1.0 - warped_mask) + warped_patch * warped_mask

            patched_batch.append(canvas)

        result = torch.stack(patched_batch, dim=0)
        jpeg_q = int(p_cfg.get("jpeg_quality", 0))
        if not augment and jpeg_q > 0:
            result = apply_jpeg_compression_batch(result, quality=jpeg_q)
        return result
