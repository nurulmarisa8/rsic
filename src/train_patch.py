"""Train a 100x100 adversarial patch with Train/Val split, tanh param, and strong EoT."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from ultralytics import YOLO

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import (
    INRIAPersonDataset,
    SampleRecord,
    collate_fn,
    load_voc_records,
    split_train_val_records,
)
from src.patch import AdversarialPatchApplier, total_variation_loss


def extract_person_confidences(raw_preds, person_cls: int = 0) -> torch.Tensor:
    """Extract per-anchor 'person' score (obj * cls for anchor-based, cls for YOLOv8/11)."""
    preds = raw_preds[0] if isinstance(raw_preds, (tuple, list)) else raw_preds

    if preds.ndim != 3:
        raise ValueError(f"Unexpected YOLO output shape: {tuple(preds.shape)}")

    # Anchor-free YOLOv8/YOLO11 Detect head: [B, 4 + num_classes, num_anchors]
    if preds.shape[1] < preds.shape[2] and preds.shape[1] >= 4 + person_cls + 1:
        scores = preds[:, 4 + person_cls, :]
        if float(scores.min().detach()) < 0.0 or float(scores.max().detach()) > 1.0:
            scores = torch.sigmoid(scores)
        return scores

    # End-to-end NMS-free: [B, num_dets, 6] -> (x1, y1, x2, y2, conf, cls)
    if preds.shape[2] == 6:
        cls_mask = (preds[:, :, 5] == person_cls).to(preds.dtype)
        return preds[:, :, 4] * cls_mask

    # Anchor-based (e.g. YOLOv5): [B, num_anchors, 5 + num_classes] -> obj * cls_person
    if preds.shape[2] >= 5 + person_cls + 1 and preds.shape[2] == 85:
        obj = preds[:, :, 4]
        cls_p = preds[:, :, 5 + person_cls]
        if float(obj.min().detach()) < 0.0 or float(obj.max().detach()) > 1.0:
            obj = torch.sigmoid(obj)
            cls_p = torch.sigmoid(cls_p)
        return obj * cls_p

    # Transposed anchor-free: [B, num_anchors, 4 + num_classes]
    if preds.shape[2] >= 4 + person_cls + 1:
        scores = preds[:, :, 4 + person_cls]
        if float(scores.min().detach()) < 0.0 or float(scores.max().detach()) > 1.0:
            scores = torch.sigmoid(scores)
        return scores

    raise ValueError(f"Unsupported YOLO output tensor shape: {tuple(preds.shape)}")


def compute_hiding_loss(
    person_scores: torch.Tensor,
    patch: torch.Tensor,
    tv_weight: float = 0.08,
    topk: int = 32,
) -> Tuple[torch.Tensor, float, float]:
    """Minimize max person score, top-k anchors, and active threshold excess + TV."""
    max_conf = person_scores.max(dim=1).values.mean()
    k = min(topk, person_scores.shape[1])
    topk_conf = torch.topk(person_scores, k=k, dim=1).values.mean()
    active_energy = (F.relu(person_scores - 0.05).sum(dim=1) / 24.0).clamp(max=5.0).mean()
    det_loss = 0.45 * max_conf + 0.40 * topk_conf + 0.15 * active_energy

    tv_loss = total_variation_loss(patch)
    total_loss = det_loss + tv_weight * tv_loss
    return total_loss, float(det_loss.detach()), float(tv_loss.detach())


def _iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


@torch.no_grad()
def evaluate_val_asr(
    yolo_eval: YOLO,
    val_records: List[SampleRecord],
    clean_val_flags: List[np.ndarray],
    patch: torch.Tensor,
    applier: AdversarialPatchApplier,
    device: torch.device,
    imgsz: int = 640,
    conf_thresh: float = 0.25,
    nms_iou: float = 0.70,
    match_iou: float = 0.50,
) -> Tuple[float, float]:
    """Measure Val Recall and Val ASR (on clean-detected persons) at IoU>=0.50."""
    total_gt = 0
    patched_tp = 0
    clean_tp_total = 0
    hidden_from_clean = 0

    for rec, c_flags in zip(val_records, clean_val_flags):
        bgr = cv2.imread(rec.image_path)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt_boxes = rec.boxes_xyxy
        total_gt += len(gt_boxes)
        clean_tp_total += int(c_flags.sum())

        img_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
        gt_t = torch.from_numpy(gt_boxes).float().to(device)
        patched_t = applier(img_t, patch, [gt_t], augment=False)
        patched_rgb = (
            patched_t.squeeze(0).clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy() * 255.0
        ).round().astype(np.uint8)

        res = yolo_eval.predict(
            cv2.cvtColor(patched_rgb, cv2.COLOR_RGB2BGR),
            imgsz=imgsz,
            conf=conf_thresh,
            iou=nms_iou,
            classes=[0],
            verbose=False,
        )[0]
        p_boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) > 0 else np.zeros((0, 4))
        p_confs = res.boxes.conf.cpu().numpy() if len(res.boxes) > 0 else np.zeros((0,))
        order = np.argsort(-p_confs)
        used = set()

        for g_idx, gt in enumerate(gt_boxes):
            detected = False
            for p_idx in order:
                if p_idx in used:
                    continue
                if _iou_xyxy(gt, p_boxes[p_idx]) >= match_iou:
                    used.add(p_idx)
                    detected = True
                    break
            if detected:
                patched_tp += 1
            elif bool(c_flags[g_idx]):
                hidden_from_clean += 1

    val_recall = (patched_tp / total_gt * 100.0) if total_gt > 0 else 0.0
    val_asr = (hidden_from_clean / clean_tp_total * 100.0) if clean_tp_total > 0 else 0.0
    return val_recall, val_asr


@torch.no_grad()
def precompute_clean_val_flags(
    yolo_eval: YOLO,
    val_records: List[SampleRecord],
    imgsz: int = 640,
    conf_thresh: float = 0.25,
    nms_iou: float = 0.70,
    match_iou: float = 0.50,
) -> List[np.ndarray]:
    """Record which Val GT persons are detected on clean images (for Val ASR)."""
    flags_list: List[np.ndarray] = []
    for rec in val_records:
        bgr = cv2.imread(rec.image_path)
        gt_boxes = rec.boxes_xyxy
        flags = np.zeros((len(gt_boxes),), dtype=bool)
        if bgr is not None and len(gt_boxes) > 0:
            res = yolo_eval.predict(
                bgr, imgsz=imgsz, conf=conf_thresh, iou=nms_iou, classes=[0], verbose=False
            )[0]
            p_boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) > 0 else np.zeros((0, 4))
            p_confs = res.boxes.conf.cpu().numpy() if len(res.boxes) > 0 else np.zeros((0,))
            order = np.argsort(-p_confs)
            used = set()
            for g_idx, gt in enumerate(gt_boxes):
                for p_idx in order:
                    if p_idx in used:
                        continue
                    if _iou_xyxy(gt, p_boxes[p_idx]) >= match_iou:
                        used.add(p_idx)
                        flags[g_idx] = True
                        break
        flags_list.append(flags)
    return flags_list


def save_patch_artifacts(patch: torch.Tensor, output_dir: str, stem: str = "patch_100x100") -> None:
    """Save a [1, 3, H, W] adversarial patch as .pt tensor and .png image."""
    os.makedirs(output_dir, exist_ok=True)
    patch_cpu = patch.detach().squeeze(0).clamp(0.0, 1.0).cpu()
    torch.save(patch_cpu, os.path.join(output_dir, f"{stem}.pt"))
    arr = (patch_cpu.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(os.path.join(output_dir, f"{stem}.png"))


def save_loss_curve(history: List[Dict[str, float]], output_dir: str) -> None:
    """Plot training loss and validation ASR curves."""
    epochs = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(8.5, 4.5))
    ax1.plot(epochs, [h["det_loss"] for h in history], label="Train Det Loss", linewidth=2)
    ax1.plot(epochs, [h["tv_loss"] for h in history], label="TV Loss", linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)

    val_pts = [h for h in history if "val_asr" in h]
    if val_pts:
        ax2 = ax1.twinx()
        ax2.plot(
            [h["epoch"] for h in val_pts],
            [h["val_asr"] for h in val_pts],
            color="crimson",
            marker="o",
            label="Val ASR (%)",
        )
        ax2.set_ylabel("Val ASR (%)", color="crimson")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    else:
        ax1.legend(loc="best")

    plt.title("Adversarial Patch (100x100) Training & Validation ASR")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=150)
    plt.close()


def save_train_preview(patched_img: torch.Tensor, output_dir: str) -> None:
    """Save one sample patched training image for quick visual verification."""
    arr = (
        patched_img.detach().clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy() * 255.0
    ).round().astype(np.uint8)
    Image.fromarray(arr).save(os.path.join(output_dir, "train_preview.png"))


def train_adversarial_patch(
    dataset_root: str = "dataset",
    output_dir: str = "outputs",
    model_name: str = "yolov8n.pt",
    patch_size: int = 100,
    patch_mode: str = "proportional",
    param_mode: str = "tanh",
    img_size: int = 640,
    epochs: int = 40,
    batch_size: int = 2,
    grad_accum: int = 4,
    lr: float = 0.05,
    tv_weight: float = 0.08,
    val_ratio: float = 0.15,
    val_every: int = 2,
    max_samples: int | None = None,
    seed: int = 42,
) -> str:
    """Optimize a 100x100 RGB patch using Train/Val split (Test stays strictly untouched)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}")
    if device.type == "cuda":
        print(f"[Train] GPU: {torch.cuda.get_device_name(0)}")

    all_train_recs = load_voc_records(dataset_root, "Train")
    if max_samples is not None:
        all_train_recs = all_train_recs[:max_samples]
    train_recs, val_recs = split_train_val_records(
        all_train_recs, val_ratio=val_ratio, seed=seed
    )
    print(
        f"[Train] Split Train/Val: {len(train_recs)} train imgs, "
        f"{len(val_recs)} val imgs (Test set strictly untouched)."
    )

    dataset = INRIAPersonDataset(
        dataset_root=dataset_root,
        split="Train",
        img_size=img_size,
        records=train_recs,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    yolo_train = YOLO(model_name)
    detector: nn.Module = yolo_train.model.to(device)
    detector.eval()
    for param in detector.parameters():
        param.requires_grad_(False)

    yolo_eval = YOLO(model_name) if val_recs else None
    clean_val_flags = (
        precompute_clean_val_flags(yolo_eval, val_recs, imgsz=img_size)
        if yolo_eval is not None and val_recs
        else []
    )

    if param_mode == "tanh":
        # Smooth tanh parameterization prevents pixel gradients dying at 0 or 1
        patch_param = torch.randn(
            1, 3, patch_size, patch_size, device=device, dtype=torch.float32
        ) * 0.5
        patch_param.requires_grad_(True)
    else:
        patch_param = torch.rand(
            1, 3, patch_size, patch_size, device=device, dtype=torch.float32, requires_grad=True
        )

    def get_patch_rgb() -> torch.Tensor:
        if param_mode == "tanh":
            return 0.5 * (torch.tanh(patch_param) + 1.0)
        return patch_param

    applier = AdversarialPatchApplier(
        patch_size=patch_size,
        mode=patch_mode,  # type: ignore[arg-type]
    ).to(device)

    optimizer = torch.optim.Adam([patch_param], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1
    )

    os.makedirs(output_dir, exist_ok=True)
    history: List[Dict[str, float]] = []
    best_val_asr = -1.0
    best_det_loss = float("inf")

    for epoch in range(1, epochs + 1):
        epoch_total = 0.0
        epoch_det = 0.0
        epoch_tv = 0.0
        steps = 0

        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}", leave=False)

        for step_idx, (imgs, boxes_list) in enumerate(pbar, start=1):
            imgs = imgs.to(device)
            patch_rgb = get_patch_rgb()
            patched_imgs = applier(imgs, patch_rgb, boxes_list, augment=True)

            if epoch == 1 and step_idx == 1:
                save_train_preview(patched_imgs[0], output_dir)

            raw_preds = detector(patched_imgs)
            person_scores = extract_person_confidences(raw_preds, person_cls=0)
            loss, det_val, tv_val = compute_hiding_loss(
                person_scores, patch_rgb, tv_weight=tv_weight
            )

            (loss / grad_accum).backward()

            if step_idx % grad_accum == 0 or step_idx == len(loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if param_mode != "tanh":
                    with torch.no_grad():
                        patch_param.clamp_(0.0, 1.0)

            epoch_total += float(loss.detach())
            epoch_det += det_val
            epoch_tv += tv_val
            steps += 1
            pbar.set_postfix(det=f"{det_val:.4f}", tv=f"{tv_val:.4f}")

        scheduler.step()

        avg_total = epoch_total / max(steps, 1)
        avg_det = epoch_det / max(steps, 1)
        avg_tv = epoch_tv / max(steps, 1)
        entry: Dict[str, float] = {
            "epoch": float(epoch),
            "total_loss": avg_total,
            "det_loss": avg_det,
            "tv_loss": avg_tv,
        }

        current_patch = get_patch_rgb()
        save_patch_artifacts(current_patch, output_dir, stem="patch_100x100")

        if yolo_eval is not None and val_recs and (epoch % val_every == 0 or epoch == epochs):
            val_rec, val_asr = evaluate_val_asr(
                yolo_eval, val_recs, clean_val_flags, current_patch, applier, device, imgsz=img_size
            )
            entry["val_recall"] = val_rec
            entry["val_asr"] = val_asr
            print(
                f"[Epoch {epoch:02d}/{epochs:02d}] det={avg_det:.4f} | tv={avg_tv:.4f} "
                f"| val_recall={val_rec:.2f}% | val_ASR={val_asr:.2f}%"
            )
            if val_asr > best_val_asr:
                best_val_asr = val_asr
                save_patch_artifacts(current_patch, output_dir, stem="patch_100x100_best")
        else:
            print(
                f"[Epoch {epoch:02d}/{epochs:02d}] total={avg_total:.4f} "
                f"| det={avg_det:.4f} | tv={avg_tv:.4f}"
            )
            if not val_recs and avg_det < best_det_loss:
                best_det_loss = avg_det
                save_patch_artifacts(current_patch, output_dir, stem="patch_100x100_best")

        history.append(entry)

    save_loss_curve(history, output_dir)
    best_png = os.path.join(output_dir, "patch_100x100_best.png")
    print(f"[Train] Done! Best Val ASR={best_val_asr:.2f}% | Saved best patch: {best_png}")
    return best_png


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 100x100 YOLO Adversarial Patch")
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--patch-size", type=int, default=100)
    parser.add_argument("--patch-mode", choices=["proportional", "fixed"], default="proportional")
    parser.add_argument("--param", choices=["tanh", "clamp"], default="tanh")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--tv-weight", type=float, default=0.08)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--val-every", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_adversarial_patch(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        model_name=args.model,
        patch_size=args.patch_size,
        patch_mode=args.patch_mode,
        param_mode=args.param,
        img_size=args.img_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        tv_weight=args.tv_weight,
        val_ratio=args.val_ratio,
        val_every=args.val_every,
        max_samples=args.max_samples,
    )
