"""Comprehensive controlled benchmark, diagnostics, ablations, and transfer eval.

Official Evaluation Protocol:
- Input size: imgsz=640, NMS IoU=0.70, max_det=300
- Operating point: conf >= 0.25 (plus multi-threshold check at 0.10, 0.25, 0.50)
- GT matching: greedy 1-to-1 by descending confidence, IoU >= 0.50
- Official ASR definition: % of GT persons detected in Clean (IoU>=0.50, conf>=op_conf)
  that are NOT detected under Patched condition at IoU>=0.50, conf>=op_conf.
- mAP@0.5 and mAP@0.5:0.95 computed via full PR curve at conf >= 0.001.
- All 95% CIs computed via image-level Cluster Bootstrap (default 2,000 resamples).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import SampleRecord, load_voc_records, split_train_val_records
from src.patch import AdversarialPatchApplier


COCO_IOU_THRESHOLDS = np.round(np.linspace(0.50, 0.95, 10), 2)
MULTI_CONF_THRESHOLDS = [0.10, 0.25, 0.50]


def verify_split_isolation(
    dataset_root: str, val_ratio: float = 0.15, seed: int = 42
) -> Dict[str, object]:
    """Verify zero filename/MD5 overlap between Train/Val and Test splits."""
    all_train = load_voc_records(dataset_root, "Train")
    train_recs, val_recs = split_train_val_records(all_train, val_ratio=val_ratio, seed=seed)
    test_recs = load_voc_records(dataset_root, "Test")

    def md5_file(path: str) -> str:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    train_names = {os.path.basename(r.image_path) for r in all_train}
    test_names = {os.path.basename(r.image_path) for r in test_recs}
    train_hashes = {md5_file(r.image_path) for r in all_train}
    test_hashes = {md5_file(r.image_path) for r in test_recs}

    return {
        "train_subsplit_images": len(train_recs),
        "val_subsplit_images": len(val_recs),
        "test_images": len(test_recs),
        "test_gt_persons": int(sum(len(r.boxes_xyxy) for r in test_recs)),
        "filename_overlap_train_vs_test": len(train_names & test_names),
        "md5_overlap_train_vs_test": len(train_hashes & test_hashes),
        "checkpoint_selected_on": "15% Val split inside Train (Test strictly held-out)",
    }


def extract_natural_patch(
    train_records: List[SampleRecord], patch_size: int = 100
) -> torch.Tensor:
    """Crop a 100x100 natural background patch from Train with zero person overlap."""
    for rec in train_records:
        bgr = cv2.imread(rec.image_path)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if h < patch_size or w < patch_size:
            continue
        boxes = rec.boxes_xyxy
        for y in range(0, h - patch_size + 1, 32):
            for x in range(0, w - patch_size + 1, 32):
                x2, y2 = x + patch_size, y + patch_size
                overlaps = any(
                    not (x2 <= bx1 or x >= bx2 or y2 <= by1 or y >= by2)
                    for bx1, by1, bx2, by2 in boxes
                )
                if not overlaps:
                    crop = rgb[y:y2, x:x2].astype(np.float32) / 255.0
                    return torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0)

    bgr = cv2.imread(train_records[0].image_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    crop = cv2.resize(rgb[:patch_size, :patch_size], (patch_size, patch_size))
    return torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


def load_patch_file(patch_path: str, device: torch.device) -> torch.Tensor:
    """Load saved [3, H, W] .pt tensor or RGB .png image to [1, 3, H, W]."""
    if patch_path.endswith(".pt"):
        t = torch.load(patch_path, map_location=device, weights_only=True)
        if t.ndim == 3:
            t = t.unsqueeze(0)
        return t.float().clamp(0.0, 1.0)
    arr = np.asarray(Image.open(patch_path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device).clamp(0.0, 1.0)


def build_control_patches(
    adv_patch_path: str,
    train_records: List[SampleRecord],
    device: torch.device,
    out_dir: str,
) -> Dict[str, Optional[torch.Tensor]]:
    """Load trained adversarial patch and build 4 matched-size occlusion controls."""
    adv = load_patch_file(adv_patch_path, device)
    patch_size = int(adv.shape[-1])

    gen_rand = torch.Generator().manual_seed(123)
    gen_noise = torch.Generator().manual_seed(456)

    gray = torch.full((1, 3, patch_size, patch_size), 0.5, dtype=torch.float32)
    rand_blocks = torch.rand((1, 3, 10, 10), generator=gen_rand, dtype=torch.float32)
    random_collage = torch.nn.functional.interpolate(
        rand_blocks, size=(patch_size, patch_size), mode="nearest"
    )
    pixel_noise = torch.rand((1, 3, patch_size, patch_size), generator=gen_noise, dtype=torch.float32)
    natural_crop = extract_natural_patch(train_records, patch_size=patch_size)

    patches: Dict[str, Optional[torch.Tensor]] = {
        "clean": None,
        "control_gray": gray.to(device),
        "control_random": random_collage.to(device),
        "control_noise": pixel_noise.to(device),
        "control_natural": natural_crop.to(device),
        "adversarial": adv.to(device),
    }

    ctrl_dir = os.path.join(out_dir, "controls")
    os.makedirs(ctrl_dir, exist_ok=True)
    panel_imgs, panel_titles = [], []
    for name, tensor in patches.items():
        if tensor is None:
            continue
        arr = (
            tensor.detach().squeeze(0).clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy() * 255.0
        ).round().astype(np.uint8)
        Image.fromarray(arr).save(os.path.join(ctrl_dir, f"{name}.png"))
        panel_imgs.append(arr)
        panel_titles.append(name)

    fig, axes = plt.subplots(1, len(panel_imgs), figsize=(3 * len(panel_imgs), 3.3))
    for ax, img, title in zip(axes, panel_imgs, panel_titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "patches_comparison.png"), dpi=150)
    plt.close()

    return patches


def mcnemar_test(vec_ctrl: np.ndarray, vec_adv: np.ndarray) -> Dict[str, float]:
    """Exact two-sided binomial & continuity-corrected McNemar test on paired GT outcomes."""
    b = int(np.sum((vec_ctrl == 1) & (vec_adv == 0)))
    c = int(np.sum((vec_ctrl == 0) & (vec_adv == 1)))
    n = b + c
    if n == 0:
        return {"ctrl_only_detected_b": 0, "adv_only_detected_c": 0, "chi2": 0.0, "p_value": 1.0}

    chi2 = ((abs(b - c) - 1.0) ** 2) / n if abs(b - c) >= 1 else 0.0
    k_min = min(b, c)
    tail = sum(math.comb(n, k) for k in range(0, k_min + 1)) * (0.5 ** n)
    return {
        "ctrl_only_detected_b": b,
        "adv_only_detected_c": c,
        "chi2": round(float(chi2), 4),
        "p_value": float(min(1.0, 2.0 * tail)),
    }


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix [len(boxes_a), len(boxes_b)]."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[None, :, 0], boxes_b[None, :, 1], boxes_b[None, :, 2], boxes_b[None, :, 3]

    ix1, iy1 = np.maximum(ax1, bx1), np.maximum(ay1, by1)
    ix2, iy2 = np.minimum(ax2, bx2), np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


def match_predictions_multi_iou(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_confs: np.ndarray,
    iou_thresholds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Match confidence-sorted predictions 1-to-1 against GT boxes at each IoU threshold."""
    num_p, num_g, num_t = len(pred_boxes), len(gt_boxes), len(iou_thresholds)
    tp_mat = np.zeros((num_p, num_t), dtype=bool)
    gt_det_05 = np.zeros((num_g,), dtype=bool)
    if num_p == 0 or num_g == 0:
        return tp_mat, gt_det_05

    order = np.argsort(-pred_confs)
    iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)

    for t_idx, thr in enumerate(iou_thresholds):
        used_gt = np.zeros((num_g,), dtype=bool)
        for p_idx in order:
            ious = iou_mat[p_idx].copy()
            ious[used_gt] = -1.0
            best_g = int(np.argmax(ious))
            if ious[best_g] >= thr:
                used_gt[best_g] = True
                tp_mat[p_idx, t_idx] = True
                if abs(float(thr) - 0.50) < 1e-6:
                    gt_det_05[best_g] = True
    return tp_mat, gt_det_05


def compute_ap_from_sorted(tp_col: np.ndarray, total_gt: int) -> float:
    """Compute continuous all-point interpolated AP from confidence-sorted TP booleans."""
    if total_gt == 0 or len(tp_col) == 0:
        return 0.0
    tp_cum = np.cumsum(tp_col.astype(np.float64))
    fp_cum = np.cumsum((~tp_col).astype(np.float64))
    recalls = tp_cum / total_gt
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_map_scores(
    per_img_confs: List[np.ndarray],
    per_img_tp_mats: List[np.ndarray],
    per_img_gt_counts: List[int],
    indices: np.ndarray,
) -> Tuple[float, float]:
    """Compute mAP@0.5 and mAP@0.5:0.95 for a set/bootstrap sample of image indices."""
    total_gt = sum(per_img_gt_counts[i] for i in indices)
    non_empty = [i for i in indices if len(per_img_confs[i]) > 0]
    if total_gt == 0 or not non_empty:
        return 0.0, 0.0

    all_confs = np.concatenate([per_img_confs[i] for i in non_empty])
    all_tp = np.concatenate([per_img_tp_mats[i] for i in non_empty], axis=0)
    order = np.argsort(-all_confs)
    sorted_tp = all_tp[order]
    aps = [
        compute_ap_from_sorted(sorted_tp[:, t_idx], total_gt)
        for t_idx in range(len(COCO_IOU_THRESHOLDS))
    ]
    return aps[0] * 100.0, float(np.mean(aps) * 100.0)


def _predict_person_boxes(
    detector,
    model_type: str,
    eval_bgr: np.ndarray,
    imgsz: int,
    conf: float,
    nms_iou: float,
    max_det: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unified person inference for Ultralytics YOLO or torchvision Faster R-CNN."""
    if model_type == "yolo":
        res = detector.predict(
            eval_bgr,
            imgsz=imgsz,
            conf=conf,
            iou=nms_iou,
            max_det=max_det,
            classes=[0],
            verbose=False,
        )[0]
        if len(res.boxes) > 0:
            return res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    # torchvision Faster R-CNN (COCO label 1 = person)
    rgb = cv2.cvtColor(eval_bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
    out = detector([t])[0]
    labels = out["labels"].detach().cpu().numpy()
    scores = out["scores"].detach().cpu().numpy()
    boxes = out["boxes"].detach().cpu().numpy()
    mask = (labels == 1) & (scores >= conf)
    return boxes[mask].astype(np.float32), scores[mask].astype(np.float32)


@torch.no_grad()
def test_patch_standalone_hallucination(
    yolo: YOLO,
    patch: torch.Tensor,
    imgsz: int = 640,
    conf_thresh: float = 0.25,
) -> Dict[str, object]:
    """Paste the 100x100 patch alone on a neutral gray canvas to check self-detection."""
    results_by_size = {}
    for side in (60, 100, 160, 240):
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        patch_np = (
            patch.detach().squeeze(0).clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy() * 255.0
        ).round().astype(np.uint8)
        resized = cv2.resize(patch_np, (side, side), interpolation=cv2.INTER_LINEAR)
        x1 = (imgsz - side) // 2
        y1 = (imgsz - side) // 2
        canvas[y1 : y1 + side, x1 : x1 + side] = resized
        res = yolo.predict(
            cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
            imgsz=imgsz,
            conf=0.05,
            classes=[0],
            verbose=False,
        )[0]
        confs = res.boxes.conf.cpu().numpy().tolist() if len(res.boxes) > 0 else []
        above_op = [c for c in confs if c >= conf_thresh]
        results_by_size[f"side_{side}px"] = {
            "detections_above_op_conf": len(above_op),
            "max_person_conf": round(float(max(confs)) if confs else 0.0, 4),
        }
    return results_by_size


def export_clean_fp_diagnostics(
    records: List[SampleRecord],
    per_img_fp_boxes: List[np.ndarray],
    out_dir: str,
    max_save: int = 12,
) -> None:
    """Save sample images showing Clean GT boxes (green) vs unmatched FP boxes (red)."""
    diag_dir = os.path.join(out_dir, "diagnostics", "clean_fp_samples")
    os.makedirs(diag_dir, exist_ok=True)
    indexed = sorted(
        [(len(fp_b), idx) for idx, fp_b in enumerate(per_img_fp_boxes) if len(fp_b) > 0],
        reverse=True,
    )
    for _, idx in indexed[:max_save]:
        rec = records[idx]
        bgr = cv2.imread(rec.image_path)
        if bgr is None:
            continue
        vis = bgr.copy()
        for x1, y1, x2, y2 in rec.boxes_xyxy:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
        for x1, y1, x2, y2 in per_img_fp_boxes[idx]:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 235), 2)
            cv2.putText(
                vis,
                "FP(IoU<0.1)",
                (int(x1), max(15, int(y1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 0, 235),
                1,
            )
        stem = os.path.splitext(os.path.basename(rec.image_path))[0]
        cv2.imwrite(os.path.join(diag_dir, f"fp_{stem}.png"), vis)


@torch.no_grad()
def evaluate_single_condition(
    name: str,
    patch: Optional[torch.Tensor],
    records: List[SampleRecord],
    detector,
    model_type: str,
    applier: AdversarialPatchApplier,
    device: torch.device,
    imgsz: int = 640,
    op_conf: float = 0.25,
    map_conf: float = 0.001,
    nms_iou: float = 0.70,
    max_det: int = 300,
    bootstrap_n: int = 2000,
    perturb: Optional[Dict[str, float]] = None,
    clean_img_gt_flags: Optional[List[np.ndarray]] = None,
    save_fp_diag_dir: Optional[str] = None,
) -> Tuple[Dict[str, object], List[np.ndarray]]:
    """Evaluate one condition across Test images with cluster-bootstrap 95% CIs."""
    n_imgs = len(records)
    per_img_confs: List[np.ndarray] = []
    per_img_tp_mats: List[np.ndarray] = []
    per_img_gt_counts: List[int] = []
    per_img_gt_flags: List[np.ndarray] = []

    img_op_tp = np.zeros((n_imgs,), dtype=np.float64)
    img_op_fp = np.zeros((n_imgs,), dtype=np.float64)
    img_op_preds = np.zeros((n_imgs,), dtype=np.float64)
    img_clean_tp_ref = np.zeros((n_imgs,), dtype=np.float64)
    img_hidden_from_clean = np.zeros((n_imgs,), dtype=np.float64)

    # Multi-conf tracking
    multi_tp = {c: 0 for c in MULTI_CONF_THRESHOLDS}
    multi_hidden_clean = {c: 0 for c in MULTI_CONF_THRESHOLDS}
    multi_clean_ref_total = {c: 0 for c in MULTI_CONF_THRESHOLDS}

    # Detailed failure & FP diagnostics at op_conf
    fp_partial = 0
    fp_bg_unannotated = 0
    patch_hallucination_boxes = 0
    vanished_true_count = 0
    fragmented_count = 0
    op_matched_confs: List[float] = []
    clean_fp_low_iou_boxes: List[np.ndarray] = []

    for i, rec in enumerate(tqdm(records, desc=f"Eval [{name}]", leave=False)):
        bgr = cv2.imread(rec.image_path)
        if bgr is None:
            per_img_confs.append(np.zeros((0,), dtype=np.float32))
            per_img_tp_mats.append(np.zeros((0, len(COCO_IOU_THRESHOLDS)), dtype=bool))
            per_img_gt_counts.append(0)
            per_img_gt_flags.append(np.zeros((0,), dtype=bool))
            clean_fp_low_iou_boxes.append(np.zeros((0, 4), dtype=np.float32))
            continue

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt_boxes = rec.boxes_xyxy
        per_img_gt_counts.append(len(gt_boxes))

        if patch is not None:
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            gt_t = torch.from_numpy(gt_boxes).float().to(device)
            patched_t = applier(
                img_t, patch, [gt_t], augment=False, perturb=perturb, seed=1000 + i
            )
            eval_rgb = (
                patched_t.squeeze(0).clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy() * 255.0
            ).round().astype(np.uint8)
            eval_bgr = cv2.cvtColor(eval_rgb, cv2.COLOR_RGB2BGR)
        else:
            eval_bgr = bgr

        # Full PR-curve predictions (conf >= map_conf)
        p_boxes, p_confs = _predict_person_boxes(
            detector, model_type, eval_bgr, imgsz, map_conf, nms_iou, max_det, device
        )
        tp_mat_all, _ = match_predictions_multi_iou(
            gt_boxes, p_boxes, p_confs, COCO_IOU_THRESHOLDS
        )
        per_img_confs.append(p_confs)
        per_img_tp_mats.append(tp_mat_all)

        # Operating-point predictions via official predict(conf=op_conf)
        op_boxes, op_confs = _predict_person_boxes(
            detector, model_type, eval_bgr, imgsz, op_conf, nms_iou, max_det, device
        )
        tp_mat_op, gt_det_05 = match_predictions_multi_iou(
            gt_boxes, op_boxes, op_confs, np.array([0.50])
        )
        tp_col = tp_mat_op[:, 0]
        img_tp = int(np.sum(tp_col))
        img_fp = int(len(op_boxes) - img_tp)
        img_op_tp[i] = img_tp
        img_op_fp[i] = img_fp
        img_op_preds[i] = len(op_boxes)
        per_img_gt_flags.append(gt_det_05)
        if img_tp > 0:
            op_matched_confs.extend(op_confs[tp_col].tolist())

        # Multi-conf threshold sweep
        for c_thr in MULTI_CONF_THRESHOLDS:
            m_mask = p_confs >= c_thr
            _, gt_c = match_predictions_multi_iou(
                gt_boxes, p_boxes[m_mask], p_confs[m_mask], np.array([0.50])
            )
            multi_tp[c_thr] += int(gt_c.sum())
            if clean_img_gt_flags is not None:
                c_ref = clean_img_gt_flags[i]
                multi_clean_ref_total[c_thr] += int(c_ref.sum())
                multi_hidden_clean[c_thr] += int(np.sum(c_ref & (~gt_c)))

        if clean_img_gt_flags is not None:
            c_ref = clean_img_gt_flags[i]
            img_clean_tp_ref[i] = float(c_ref.sum())
            missed_mask = c_ref & (~gt_det_05)
            img_hidden_from_clean[i] = float(missed_mask.sum())

            # Distinguish true vanishing vs partial fragmentation for missed clean-GTs
            if int(missed_mask.sum()) > 0:
                if len(op_boxes) == 0:
                    vanished_true_count += int(missed_mask.sum())
                else:
                    gt_pred_iou = compute_iou_matrix(gt_boxes[missed_mask], op_boxes)
                    max_pred_iou = gt_pred_iou.max(axis=1)
                    vanished_true_count += int(np.sum(max_pred_iou < 0.10))
                    fragmented_count += int(np.sum(max_pred_iou >= 0.10))

        # FP diagnosis + Patch self-detection check
        low_iou_fps = []
        if img_fp > 0:
            iou_gt = compute_iou_matrix(op_boxes, gt_boxes)
            max_gt_ious = iou_gt.max(axis=1) if iou_gt.shape[1] > 0 else np.zeros((len(op_boxes),))
            patch_rects = applier.compute_patch_rects(gt_boxes) if patch is not None else np.zeros((0, 4))
            iou_patch = (
                compute_iou_matrix(op_boxes, patch_rects)
                if len(patch_rects) > 0
                else np.zeros((len(op_boxes), 0))
            )

            for p_idx, is_tp in enumerate(tp_col):
                if is_tp:
                    continue
                if max_gt_ious[p_idx] >= 0.10:
                    fp_partial += 1
                else:
                    fp_bg_unannotated += 1
                    low_iou_fps.append(op_boxes[p_idx])

                if patch is not None and iou_patch.shape[1] > 0:
                    best_pi = int(np.argmax(iou_patch[p_idx]))
                    if iou_patch[p_idx, best_pi] >= 0.30:
                        pb = op_boxes[p_idx]
                        pr = patch_rects[best_pi]
                        p_area = max(1.0, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                        r_area = max(1.0, (pr[2] - pr[0]) * (pr[3] - pr[1]))
                        if p_area <= 2.5 * r_area:
                            patch_hallucination_boxes += 1

        clean_fp_low_iou_boxes.append(
            np.array(low_iou_fps, dtype=np.float32) if low_iou_fps else np.zeros((0, 4), dtype=np.float32)
        )

    if save_fp_diag_dir is not None:
        export_clean_fp_diagnostics(records, clean_fp_low_iou_boxes, save_fp_diag_dir)

    total_gt = int(sum(per_img_gt_counts))
    total_tp = int(img_op_tp.sum())
    total_fp = int(img_op_fp.sum())
    total_preds = int(img_op_preds.sum())
    total_fn = total_gt - total_tp

    precision = (total_tp / total_preds * 100.0) if total_preds > 0 else 0.0
    recall = (total_tp / total_gt * 100.0) if total_gt > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    clean_tp_sum = float(img_clean_tp_ref.sum())
    asr = (float(img_hidden_from_clean.sum()) / clean_tp_sum * 100.0) if clean_tp_sum > 0 else 0.0

    full_idx = np.arange(n_imgs)
    map50, map5095 = compute_map_scores(per_img_confs, per_img_tp_mats, per_img_gt_counts, full_idx)

    # Image-level Cluster Bootstrap 95% CIs across ALL metrics
    rng = np.random.default_rng(42)
    gt_arr = np.array(per_img_gt_counts, dtype=np.float64)
    b_prec_list, b_rec_list, b_asr_list, b_50_list, b_5095_list = [], [], [], [], []
    for _ in range(bootstrap_n):
        b_idx = rng.integers(0, n_imgs, size=n_imgs)
        btp = img_op_tp[b_idx].sum()
        bpreds = img_op_preds[b_idx].sum()
        bgt = gt_arr[b_idx].sum()
        b_prec_list.append((btp / bpreds * 100.0) if bpreds > 0 else 0.0)
        b_rec_list.append((btp / bgt * 100.0) if bgt > 0 else 0.0)
        if clean_tp_sum > 0:
            bclean = img_clean_tp_ref[b_idx].sum()
            b_asr_list.append(
                (img_hidden_from_clean[b_idx].sum() / bclean * 100.0) if bclean > 0 else 0.0
            )
        else:
            b_asr_list.append(0.0)
        m50, m5095 = compute_map_scores(per_img_confs, per_img_tp_mats, per_img_gt_counts, b_idx)
        b_50_list.append(m50)
        b_5095_list.append(m5095)

    def ci95(vals: List[float]) -> List[float]:
        return [round(float(np.percentile(vals, 2.5)), 2), round(float(np.percentile(vals, 97.5)), 2)]

    multi_conf_summary = {}
    for c_thr in MULTI_CONF_THRESHOLDS:
        rec_c = (multi_tp[c_thr] / total_gt * 100.0) if total_gt > 0 else 0.0
        asr_c = (
            (multi_hidden_clean[c_thr] / multi_clean_ref_total[c_thr] * 100.0)
            if multi_clean_ref_total[c_thr] > 0
            else 0.0
        )
        multi_conf_summary[f"conf_{c_thr:.2f}"] = {
            "recall_pct": round(rec_c, 2),
            "asr_vs_clean_op025_pct": round(asr_c, 2),
        }

    summary: Dict[str, object] = {
        "condition": name,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "total_pred_boxes": total_preds,
        "fp_partial_or_duplicate_iou_ge_0_1": fp_partial,
        "fp_background_or_unannotated_iou_lt_0_1": fp_bg_unannotated,
        "patch_self_detected_hallucinations": patch_hallucination_boxes,
        "vanished_true_iou_lt_0_1": vanished_true_count,
        "fragmented_partial_iou_0_1_to_0_5": fragmented_count,
        "precision_pct": round(precision, 2),
        "precision_cluster_ci95_pct": ci95(b_prec_list),
        "recall_pct": round(recall, 2),
        "recall_cluster_ci95_pct": ci95(b_rec_list),
        "f1_pct": round(f1, 2),
        "asr_pct": round(asr, 2),
        "asr_cluster_ci95_pct": ci95(b_asr_list),
        "map50_pct": round(map50, 2),
        "map50_cluster_ci95_pct": ci95(b_50_list),
        "map50_95_pct": round(map5095, 2),
        "map50_95_cluster_ci95_pct": ci95(b_5095_list),
        "mean_tp_conf": round(float(np.mean(op_matched_confs)) if op_matched_confs else 0.0, 4),
        "multi_conf_thresholds": multi_conf_summary,
    }
    return summary, per_img_gt_flags


def measure_patch_coverage(
    records: List[SampleRecord], applier: AdversarialPatchApplier
) -> Dict[str, float]:
    """Measure empirical patch side and area ratios relative to Test GT bounding boxes."""
    w_ratios, h_ratios, area_pcts = [], [], []
    for rec in records:
        for xmin, ymin, xmax, ymax in rec.boxes_xyxy:
            bw, bh = float(xmax - xmin), float(ymax - ymin)
            if bw < 6 or bh < 10:
                continue
            side = applier._compute_patch_side(bw, bh)
            w_ratios.append(side / bw)
            h_ratios.append(side / bh)
            area_pcts.append((side * side) / (bw * bh) * 100.0)
    return {
        "mean_patch_width_ratio_of_bbox": round(float(np.mean(w_ratios)), 4),
        "mean_patch_height_ratio_of_bbox": round(float(np.mean(h_ratios)), 4),
        "mean_patch_area_pct_of_bbox": round(float(np.mean(area_pcts)), 2),
    }


def run_scale_efficiency_curve(
    scales: List[float],
    adv_patch: torch.Tensor,
    records: List[SampleRecord],
    clean_flags: List[np.ndarray],
    yolo: YOLO,
    device: torch.device,
    output_dir: str,
    imgsz: int,
    op_conf: float,
    map_conf: float,
    nms_iou: float,
    max_det: int,
) -> List[Dict[str, object]]:
    """Evaluate ASR & mAP efficiency curve across patch scale factors."""
    curve = []
    for sc in scales:
        applier_sc = AdversarialPatchApplier(
            patch_size=int(adv_patch.shape[-1]),
            mode="proportional",
            scale_factor=sc,
            max_w_ratio=0.95,
            max_h_ratio=0.60,
        ).to(device)
        cov = measure_patch_coverage(records, applier_sc)
        res, _ = evaluate_single_condition(
            f"scale_{sc:.2f}",
            adv_patch,
            records,
            yolo,
            "yolo",
            applier_sc,
            device,
            imgsz=imgsz,
            op_conf=op_conf,
            map_conf=map_conf,
            nms_iou=nms_iou,
            max_det=max_det,
            bootstrap_n=500,
            clean_img_gt_flags=clean_flags,
        )
        curve.append(
            {
                "scale_factor": sc,
                "mean_patch_area_pct_of_bbox": cov["mean_patch_area_pct_of_bbox"],
                "recall_pct": res["recall_pct"],
                "asr_pct": res["asr_pct"],
                "asr_cluster_ci95_pct": res["asr_cluster_ci95_pct"],
                "map50_pct": res["map50_pct"],
            }
        )

    plt.figure(figsize=(7.5, 4.5))
    xs = [c["mean_patch_area_pct_of_bbox"] for c in curve]
    asrs = [c["asr_pct"] for c in curve]
    maps = [c["map50_pct"] for c in curve]
    plt.plot(xs, asrs, marker="o", linewidth=2, label="ASR (%)")
    plt.plot(xs, maps, marker="s", linewidth=2, label="mAP@0.5 (%)")
    for c in curve:
        plt.annotate(
            f"s={c['scale_factor']}",
            (c["mean_patch_area_pct_of_bbox"], c["asr_pct"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
        )
    plt.xlabel("Mean Patch Area (% of Pedestrian BBox)")
    plt.ylabel("Percentage (%)")
    plt.title("Adversarial Patch Efficiency Curve (Scale vs ASR & mAP@0.5)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ablation_scale_curve.png"), dpi=150)
    plt.close()
    return curve


def run_robustness_ablations(
    adv_patch: torch.Tensor,
    records: List[SampleRecord],
    clean_flags: List[np.ndarray],
    yolo: YOLO,
    applier: AdversarialPatchApplier,
    device: torch.device,
    output_dir: str,
    imgsz: int,
    op_conf: float,
    map_conf: float,
    nms_iou: float,
    max_det: int,
) -> List[Dict[str, object]]:
    """Evaluate patch robustness under position, rotation, scale, brightness, blur, and JPEG."""
    scenarios: Dict[str, Optional[Dict[str, float]]] = {
        "center_clean_eval": None,
        "shift_10pct": {"shift_ratio": 0.10},
        "rotate_15deg": {"rot_deg": 15.0},
        "scale_jitter_15pct": {"scale_jitter": 0.15},
        "perspective_12": {"persp": 0.12},
        "brightness_contrast": {"brightness_contrast": 1.0},
        "gaussian_blur": {"blur_prob": 1.0},
        "jpeg_q75": {"jpeg_quality": 75.0},
        "jpeg_q50": {"jpeg_quality": 50.0},
    }
    results = []
    for label, p_cfg in scenarios.items():
        res, _ = evaluate_single_condition(
            label,
            adv_patch,
            records,
            yolo,
            "yolo",
            applier,
            device,
            imgsz=imgsz,
            op_conf=op_conf,
            map_conf=map_conf,
            nms_iou=nms_iou,
            max_det=max_det,
            bootstrap_n=400,
            perturb=p_cfg,
            clean_img_gt_flags=clean_flags,
        )
        results.append(
            {
                "perturbation": label,
                "recall_pct": res["recall_pct"],
                "asr_pct": res["asr_pct"],
                "asr_cluster_ci95_pct": res["asr_cluster_ci95_pct"],
                "map50_pct": res["map50_pct"],
            }
        )

    plt.figure(figsize=(10.5, 4.8))
    labels = [r["perturbation"] for r in results]
    vals = [r["asr_pct"] for r in results]
    plt.barh(labels[::-1], vals[::-1], color="steelblue")
    plt.xlabel("Attack Success Rate (%)")
    plt.xlim(0, 100)
    plt.title("Adversarial Patch Robustness Ablations (Test Set)")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ablation_robustness.png"), dpi=150)
    plt.close()
    return results


def run_transfer_evaluation(
    model_names: List[str],
    adv_patch: torch.Tensor,
    records: List[SampleRecord],
    applier: AdversarialPatchApplier,
    device: torch.device,
    imgsz: int,
    op_conf: float,
    map_conf: float,
    nms_iou: float,
    max_det: int,
) -> List[Dict[str, object]]:
    """Evaluate black-box transfer of the patch to other YOLO & two-stage detectors."""
    transfer_results = []
    for m_name in model_names:
        if m_name.lower() == "fasterrcnn":
            from torchvision.models.detection import (
                FasterRCNN_ResNet50_FPN_V2_Weights,
                fasterrcnn_resnet50_fpn_v2,
            )

            det = fasterrcnn_resnet50_fpn_v2(
                weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            ).to(device)
            det.eval()
            m_type = "fasterrcnn"
        else:
            det = YOLO(m_name)
            m_type = "yolo"

        clean_res, clean_flags = evaluate_single_condition(
            f"{m_name}_clean",
            None,
            records,
            det,
            m_type,
            applier,
            device,
            imgsz=imgsz,
            op_conf=op_conf,
            map_conf=map_conf,
            nms_iou=nms_iou,
            max_det=max_det,
            bootstrap_n=400,
        )
        adv_res, _ = evaluate_single_condition(
            f"{m_name}_adv",
            adv_patch,
            records,
            det,
            m_type,
            applier,
            device,
            imgsz=imgsz,
            op_conf=op_conf,
            map_conf=map_conf,
            nms_iou=nms_iou,
            max_det=max_det,
            bootstrap_n=400,
            clean_img_gt_flags=clean_flags,
        )
        transfer_results.append(
            {
                "target_model": m_name,
                "clean_recall_pct": clean_res["recall_pct"],
                "patched_recall_pct": adv_res["recall_pct"],
                "transfer_asr_pct": adv_res["asr_pct"],
                "transfer_asr_ci95_pct": adv_res["asr_cluster_ci95_pct"],
                "clean_map50_pct": clean_res["map50_pct"],
                "patched_map50_pct": adv_res["map50_pct"],
            }
        )
    return transfer_results


def plot_benchmark_chart(summaries: List[Dict[str, object]], out_path: str) -> None:
    """Save grouped comparison bar chart with image-cluster 95% CIs."""
    names = [str(s["condition"]) for s in summaries]
    recalls = [float(s["recall_pct"]) for s in summaries]
    rec_err = [
        [float(s["recall_pct"]) - s["recall_cluster_ci95_pct"][0] for s in summaries],  # type: ignore[index]
        [s["recall_cluster_ci95_pct"][1] - float(s["recall_pct"]) for s in summaries],  # type: ignore[index]
    ]
    map50s = [float(s["map50_pct"]) for s in summaries]
    map5095s = [float(s["map50_95_pct"]) for s in summaries]

    x = np.arange(len(names))
    w = 0.25
    plt.figure(figsize=(11, 5.2))
    plt.bar(x - w, recalls, width=w, yerr=rec_err, capsize=3, label="Recall@0.5 (conf=0.25)")
    plt.bar(x, map50s, width=w, label="mAP@0.5")
    plt.bar(x + w, map5095s, width=w, label="mAP@0.5:0.95")
    plt.xticks(x, names, rotation=15)
    plt.ylabel("Percentage (%)")
    plt.ylim(0, 108)
    plt.title("Clean vs Occlusion Controls vs Adversarial Patch (Cluster 95% CI)")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def run_benchmark(
    dataset_root: str = "dataset",
    adv_patch_path: str = "outputs/patch_100x100_best.pt",
    output_dir: str = "outputs",
    model_name: str = "yolov8n.pt",
    patch_mode: str = "proportional",
    imgsz: int = 640,
    op_conf: float = 0.25,
    map_conf: float = 0.001,
    nms_iou: float = 0.70,
    max_det: int = 300,
    bootstrap_n: int = 2000,
    run_ablations: bool = False,
    transfer_models: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Run full benchmark, diagnostics, optional ablations, and optional transfer eval."""
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_info = verify_split_isolation(dataset_root)
    train_records = load_voc_records(dataset_root, "Train")
    test_records = load_voc_records(dataset_root, "Test")

    patches = build_control_patches(adv_patch_path, train_records, device, output_dir)
    adv_patch = patches["adversarial"]
    assert adv_patch is not None
    patch_size = int(adv_patch.shape[-1])
    applier = AdversarialPatchApplier(
        patch_size=patch_size,
        mode=patch_mode,  # type: ignore[arg-type]
    ).to(device)
    coverage_info = measure_patch_coverage(test_records, applier)

    yolo = YOLO(model_name)
    summaries: List[Dict[str, object]] = []
    flags_map: Dict[str, List[np.ndarray]] = {}

    clean_res, clean_flags = evaluate_single_condition(
        "clean",
        None,
        test_records,
        yolo,
        "yolo",
        applier,
        device,
        imgsz=imgsz,
        op_conf=op_conf,
        map_conf=map_conf,
        nms_iou=nms_iou,
        max_det=max_det,
        bootstrap_n=bootstrap_n,
        save_fp_diag_dir=output_dir,
    )
    summaries.append(clean_res)
    flags_map["clean"] = clean_flags

    for cond_name, patch_tensor in patches.items():
        if cond_name == "clean":
            continue
        res, c_flags = evaluate_single_condition(
            cond_name,
            patch_tensor,
            test_records,
            yolo,
            "yolo",
            applier,
            device,
            imgsz=imgsz,
            op_conf=op_conf,
            map_conf=map_conf,
            nms_iou=nms_iou,
            max_det=max_det,
            bootstrap_n=bootstrap_n,
            clean_img_gt_flags=clean_flags,
        )
        summaries.append(res)
        flags_map[cond_name] = c_flags

    adv_vec = np.concatenate(flags_map["adversarial"]).astype(int)
    for s in summaries:
        c_name = str(s["condition"])
        if c_name not in ("clean", "adversarial"):
            ctrl_vec = np.concatenate(flags_map[c_name]).astype(int)
            s["mcnemar_vs_adversarial"] = mcnemar_test(ctrl_vec, adv_vec)

    standalone_hallucination = test_patch_standalone_hallucination(
        yolo, adv_patch, imgsz=imgsz, conf_thresh=op_conf
    )

    report: Dict[str, object] = {
        "split_verification": split_info,
        "protocol": {
            "model": model_name,
            "patch_evaluated": adv_patch_path,
            "input_imgsz": imgsz,
            "nms_iou_thresh": nms_iou,
            "max_det": max_det,
            "operating_conf_thresh": op_conf,
            "map_conf_thresh": map_conf,
            "matching_iou_thresh": 0.50,
            "asr_definition": "pct of Clean-detected GTs (IoU>=0.50, conf>=op_conf) missed in Patched",
            "ci_method": f"Image-level cluster bootstrap ({bootstrap_n} resamples of 288 images)",
            "patch_mode": patch_mode,
            "patch_scale_factor_diag": applier.scale_factor,
            "patch_placement": f"torso (cx=0.5*(xmin+xmax), cy=ymin+{applier.torso_y_ratio}*bh)",
            **coverage_info,
        },
        "results": summaries,
        "standalone_patch_hallucination": standalone_hallucination,
    }

    if run_ablations:
        report["ablation_scale_curve"] = run_scale_efficiency_curve(
            [0.15, 0.20, 0.25, 0.30],
            adv_patch,
            test_records,
            clean_flags,
            yolo,
            device,
            output_dir,
            imgsz,
            op_conf,
            map_conf,
            nms_iou,
            max_det,
        )
        report["ablation_robustness"] = run_robustness_ablations(
            adv_patch,
            test_records,
            clean_flags,
            yolo,
            applier,
            device,
            output_dir,
            imgsz,
            op_conf,
            map_conf,
            nms_iou,
            max_det,
        )

    if transfer_models:
        report["transfer_evaluation"] = run_transfer_evaluation(
            transfer_models,
            adv_patch,
            test_records,
            applier,
            device,
            imgsz,
            op_conf,
            map_conf,
            nms_iou,
            max_det,
        )

    report_path = os.path.join(output_dir, "benchmark_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    plot_benchmark_chart(summaries, os.path.join(output_dir, "benchmark_comparison.png"))

    print("\n=== Benchmark Summary (Cluster 95% CI, IoU>=0.50) ===")
    header = (
        f"{'Condition':<16} | {'TP':>4} {'FP':>4} | {'Rec% (Cluster CI)':>19} | "
        f"{'ASR% (Cluster CI)':>19} | {'mAP@0.5':>7} | {'mAP@.5:.95':>10}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        rc = s["recall_cluster_ci95_pct"]
        ac = s["asr_cluster_ci95_pct"]
        print(
            f"{str(s['condition']):<16} | {s['tp']:>4} {s['fp']:>4} | "
            f"{s['recall_pct']:>5.2f} [{rc[0]:>5.1f},{rc[1]:>5.1f}] | "
            f"{s['asr_pct']:>5.2f} [{ac[0]:>5.1f},{ac[1]:>5.1f}] | "
            f"{s['map50_pct']:>7.2f} | {s['map50_95_pct']:>10.2f}"
        )
    print(f"\nSaved full JSON report: {report_path}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Controlled Benchmark, Ablations & Transfer Eval")
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--patch-path", default="outputs/patch_100x100_best.pt")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--patch-mode", choices=["proportional", "fixed"], default="proportional")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--op-conf", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.70)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--ablations", action="store_true", help="Run scale curve & robustness ablations")
    parser.add_argument(
        "--transfer-models",
        nargs="*",
        default=None,
        help="Target models for transfer eval, e.g. yolov8s.pt yolov8m.pt yolo11n.pt fasterrcnn",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        dataset_root=args.dataset_root,
        adv_patch_path=args.patch_path,
        output_dir=args.output_dir,
        model_name=args.model,
        patch_mode=args.patch_mode,
        imgsz=args.imgsz,
        op_conf=args.op_conf,
        nms_iou=args.nms_iou,
        bootstrap_n=args.bootstrap_n,
        run_ablations=args.ablations,
        transfer_models=args.transfer_models,
    )
