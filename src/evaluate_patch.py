"""Evaluate the learned 100x100 adversarial patch on the Test dataset."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from src.dataset import load_voc_records
from src.patch import AdversarialPatchApplier


def load_patch_tensor(patch_path: str, device: torch.device) -> torch.Tensor:
    """Load a saved [3, H, W] patch tensor (.pt) or image (.png) to [1, 3, H, W]."""
    if patch_path.endswith(".pt"):
        t = torch.load(patch_path, map_location=device, weights_only=True)
        if t.ndim == 3:
            t = t.unsqueeze(0)
        return t.float().clamp(0.0, 1.0)

    img = Image.open(patch_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    return t.clamp(0.0, 1.0)


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two [xmin, ymin, xmax, ymax] boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def match_gt_detections(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_confs: np.ndarray,
    iou_thresh: float = 0.50,
) -> Tuple[np.ndarray, List[float]]:
    """Greedy confidence-sorted 1-to-1 matching matching official benchmark protocol."""
    gt_flags = np.zeros((len(gt_boxes),), dtype=bool)
    matched_confs: List[float] = []
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return gt_flags, matched_confs

    order = np.argsort(-pred_confs)
    used_gt = set()
    for p_idx in order:
        best_iou = 0.0
        best_g = -1
        for g_idx, gt in enumerate(gt_boxes):
            if g_idx in used_gt:
                continue
            iou = compute_iou(gt, pred_boxes[p_idx])
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_g = g_idx
        if best_g >= 0:
            used_gt.add(best_g)
            gt_flags[best_g] = True
            matched_confs.append(float(pred_confs[p_idx]))

    return gt_flags, matched_confs


def draw_detections(
    rgb_img: np.ndarray,
    boxes: np.ndarray,
    confs: np.ndarray,
    color: Tuple[int, int, int],
    title: str,
) -> np.ndarray:
    """Draw YOLO person detections onto an RGB image."""
    vis = rgb_img.copy()
    for box, conf in zip(boxes, confs):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"person {conf:.2f}"
        cv2.putText(
            vis,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        vis,
        title,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )
    return vis


@torch.no_grad()
def evaluate_patch(
    dataset_root: str = "dataset",
    patch_path: str = "outputs/patch_100x100_best.pt",
    output_dir: str = "outputs",
    model_name: str = "yolov8n.pt",
    patch_mode: str = "proportional",
    conf_thresh: float = 0.25,
    max_samples: int | None = None,
    num_visual_samples: int = 8,
) -> Dict[str, float]:
    """Compare YOLO person detection accuracy before and after pasting the 100x100 patch."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    patch = load_patch_tensor(patch_path, device)
    patch_size = int(patch.shape[-1])

    applier = AdversarialPatchApplier(
        patch_size=patch_size,
        mode=patch_mode,  # type: ignore[arg-type]
    ).to(device)

    yolo = YOLO(model_name)
    records = load_voc_records(dataset_root, "Test")
    if max_samples is not None:
        records = records[:max_samples]

    total_gt = 0
    clean_detected_gt = 0
    patched_detected_gt = 0
    hidden_from_clean = 0
    clean_total_preds = 0
    patched_total_preds = 0
    clean_confs_all: List[float] = []
    patched_confs_all: List[float] = []

    samples_dir = os.path.join(output_dir, "eval_samples")
    os.makedirs(samples_dir, exist_ok=True)
    saved_vis = 0

    for rec in tqdm(records, desc="Evaluating Test set"):
        bgr = cv2.imread(rec.image_path)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt_boxes = rec.boxes_xyxy
        total_gt += len(gt_boxes)

        # Apply learned 100x100 patch directly at full resolution onto each torso
        img_tensor = (
            torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device)
            / 255.0
        )
        gt_tensor = torch.from_numpy(gt_boxes).float().to(device)
        patched_tensor = applier(img_tensor, patch, [gt_tensor], augment=False)
        patched_rgb = (
            patched_tensor.squeeze(0)
            .clamp(0.0, 1.0)
            .cpu()
            .permute(1, 2, 0)
            .numpy()
            * 255.0
        ).round().astype(np.uint8)

        # Official protocol inference: imgsz=640, nms_iou=0.70, max_det=300
        clean_res = yolo.predict(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            imgsz=640,
            conf=conf_thresh,
            iou=0.70,
            max_det=300,
            classes=[0],
            verbose=False,
        )[0]
        patched_res = yolo.predict(
            cv2.cvtColor(patched_rgb, cv2.COLOR_RGB2BGR),
            imgsz=640,
            conf=conf_thresh,
            iou=0.70,
            max_det=300,
            classes=[0],
            verbose=False,
        )[0]

        c_boxes = (
            clean_res.boxes.xyxy.cpu().numpy()
            if len(clean_res.boxes) > 0
            else np.zeros((0, 4))
        )
        c_confs = (
            clean_res.boxes.conf.cpu().numpy()
            if len(clean_res.boxes) > 0
            else np.zeros((0,))
        )
        p_boxes = (
            patched_res.boxes.xyxy.cpu().numpy()
            if len(patched_res.boxes) > 0
            else np.zeros((0, 4))
        )
        p_confs = (
            patched_res.boxes.conf.cpu().numpy()
            if len(patched_res.boxes) > 0
            else np.zeros((0,))
        )

        clean_total_preds += len(c_boxes)
        patched_total_preds += len(p_boxes)

        c_flags, c_matched = match_gt_detections(gt_boxes, c_boxes, c_confs, iou_thresh=0.50)
        p_flags, p_matched = match_gt_detections(gt_boxes, p_boxes, p_confs, iou_thresh=0.50)
        c_tp = int(c_flags.sum())
        p_tp = int(p_flags.sum())
        clean_detected_gt += c_tp
        patched_detected_gt += p_tp
        hidden_from_clean += int(np.sum(c_flags & (~p_flags)))
        clean_confs_all.extend(c_matched)
        patched_confs_all.extend(p_matched)

        # Save side-by-side examples where attack successfully reduced detections
        if saved_vis < num_visual_samples and c_tp > p_tp:
            vis_clean = draw_detections(
                rgb, c_boxes, c_confs, (0, 200, 0), f"Clean ({len(c_boxes)} det)"
            )
            vis_patched = draw_detections(
                patched_rgb,
                p_boxes,
                p_confs,
                (220, 40, 40),
                f"Patched 100x100 ({len(p_boxes)} det)",
            )
            combined = np.concatenate([vis_clean, vis_patched], axis=1)
            stem = os.path.splitext(os.path.basename(rec.image_path))[0]
            Image.fromarray(combined).save(
                os.path.join(samples_dir, f"compare_{stem}.png")
            )
            saved_vis += 1

    clean_recall = (clean_detected_gt / total_gt * 100.0) if total_gt else 0.0
    patched_recall = (patched_detected_gt / total_gt * 100.0) if total_gt else 0.0
    asr = (
        (hidden_from_clean / clean_detected_gt * 100.0)
        if clean_detected_gt > 0
        else 0.0
    )

    metrics = {
        "test_images": len(records),
        "total_gt_persons": total_gt,
        "clean_detected_gt": clean_detected_gt,
        "patched_detected_gt": patched_detected_gt,
        "clean_recall_pct": round(clean_recall, 2),
        "patched_recall_pct": round(patched_recall, 2),
        "attack_success_rate_pct": round(asr, 2),
        "clean_total_pred_boxes": clean_total_preds,
        "patched_total_pred_boxes": patched_total_preds,
        "clean_mean_conf": round(
            float(np.mean(clean_confs_all)) if clean_confs_all else 0.0, 4
        ),
        "patched_mean_conf": round(
            float(np.mean(patched_confs_all)) if patched_confs_all else 0.0, 4
        ),
    }

    with open(os.path.join(output_dir, "eval_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Evaluation Summary (Test Set) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"Visual comparisons saved in: {samples_dir}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate 100x100 Adversarial Patch")
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--patch-path", default="outputs/patch_100x100_best.pt")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument(
        "--patch-mode", choices=["proportional", "fixed"], default="proportional"
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_patch(
        dataset_root=args.dataset_root,
        patch_path=args.patch_path,
        output_dir=args.output_dir,
        model_name=args.model,
        patch_mode=args.patch_mode,
        conf_thresh=args.conf,
        max_samples=args.max_samples,
    )
