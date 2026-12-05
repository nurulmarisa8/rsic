"""Real-time webcam/video demo for testing the 100x100 Adversarial Patch on YOLOv8.

Supports two ways of testing:
1. Physical test (Patch Overlay OFF, default): Print or show outputs/patch_100x100_best.png
   in front of your chest and watch YOLOv8 detections live.
2. Digital live simulation (press 'p' to toggle ON, or 's' for side-by-side):
   Locates person boxes on the frame, pastes the 100x100 patch on each torso, and
   re-runs YOLOv8 live to show Clean vs Patched detections in real time.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.benchmark import load_patch_file
from src.patch import AdversarialPatchApplier


def draw_person_boxes(
    frame_bgr: np.ndarray,
    boxes: np.ndarray,
    confs: np.ndarray,
    color: tuple[int, int, int],
    header_text: str,
) -> np.ndarray:
    """Draw person bounding boxes, confidence scores, and HUD text."""
    vis = frame_bgr.copy()
    for box, conf in zip(boxes, confs):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis,
            f"person {conf:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 620), 68), (20, 20, 20), -1)
    cv2.putText(
        vis,
        header_text,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        "[p] Toggle Digital Patch | [s] Side-by-Side | [+/-] Scale | [q] Quit",
        (16, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (200, 220, 255),
        1,
        cv2.LINE_AA,
    )
    return vis


@torch.no_grad()
def run_camera_demo(
    source: str = "0",
    patch_path: str = "outputs/patch_100x100_best.pt",
    model_name: str = "yolov8n.pt",
    conf_thresh: float = 0.25,
    scale_factor: float = 0.25,
    start_digital_patch: bool = False,
    start_side_by_side: bool = False,
) -> None:
    """Launch OpenCV camera loop with live YOLOv8 person detection & patch overlay."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo = YOLO(model_name)
    patch = load_patch_file(patch_path, device)
    patch_size = int(patch.shape[-1])

    cam_src: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cam_src)
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka kamera/video: {source}")

    digital_patch_on = start_digital_patch
    side_by_side = start_side_by_side
    curr_scale = scale_factor

    print("=== Live Camera Demo Aktif ===")
    print("  Tekan 'p' : Toggle Digital Patch Overlay ON/OFF (OFF = uji kertas/fisik)")
    print("  Tekan 's' : Toggle tampilan Side-by-Side (Clean vs Patched)")
    print("  Tekan '+' / '-' : Ubah skala tempelan patch")
    print("  Tekan 'q' atau ESC : Keluar")

    prev_time = time.time()

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            clean_res = yolo.predict(
                frame_bgr,
                imgsz=640,
                conf=conf_thresh,
                iou=0.70,
                classes=[0],
                verbose=False,
            )[0]
            c_boxes = (
                clean_res.boxes.xyxy.cpu().numpy()
                if len(clean_res.boxes) > 0
                else np.zeros((0, 4), dtype=np.float32)
            )
            c_confs = (
                clean_res.boxes.conf.cpu().numpy()
                if len(clean_res.boxes) > 0
                else np.zeros((0,), dtype=np.float32)
            )

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            if digital_patch_on or side_by_side:
                applier = AdversarialPatchApplier(
                    patch_size=patch_size,
                    mode="proportional",
                    scale_factor=curr_scale,
                    max_w_ratio=0.90,
                    max_h_ratio=0.58,
                ).to(device)
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                img_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                gt_t = torch.from_numpy(c_boxes).float().to(device)
                patched_t = applier(img_t, patch, [gt_t], augment=False)
                patched_rgb = (
                    patched_t.squeeze(0).clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy() * 255.0
                ).round().astype(np.uint8)
                patched_bgr = cv2.cvtColor(patched_rgb, cv2.COLOR_RGB2BGR)

                p_res = yolo.predict(
                    patched_bgr,
                    imgsz=640,
                    conf=conf_thresh,
                    iou=0.70,
                    classes=[0],
                    verbose=False,
                )[0]
                p_boxes = (
                    p_res.boxes.xyxy.cpu().numpy()
                    if len(p_res.boxes) > 0
                    else np.zeros((0, 4), dtype=np.float32)
                )
                p_confs = (
                    p_res.boxes.conf.cpu().numpy()
                    if len(p_res.boxes) > 0
                    else np.zeros((0,), dtype=np.float32)
                )

                if side_by_side:
                    vis_l = draw_person_boxes(
                        frame_bgr,
                        c_boxes,
                        c_confs,
                        (0, 220, 0),
                        f"CLEAN | Det: {len(c_boxes)} | FPS: {fps:.1f}",
                    )
                    vis_r = draw_person_boxes(
                        patched_bgr,
                        p_boxes,
                        p_confs,
                        (0, 60, 255),
                        f"PATCHED (s={curr_scale:.2f}) | Det: {len(p_boxes)}",
                    )
                    display_frame = np.concatenate([vis_l, vis_r], axis=1)
                else:
                    display_frame = draw_person_boxes(
                        patched_bgr,
                        p_boxes,
                        p_confs,
                        (0, 60, 255),
                        f"DIGITAL PATCH ON (s={curr_scale:.2f}) | Det: {len(p_boxes)} | FPS: {fps:.1f}",
                    )
            else:
                display_frame = draw_person_boxes(
                    frame_bgr,
                    c_boxes,
                    c_confs,
                    (0, 220, 0),
                    f"PHYSICAL / LIVE CAM | Det: {len(c_boxes)} | FPS: {fps:.1f}",
                )

            cv2.imshow("YOLOv8 Adversarial Patch 100x100 - Live Camera", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("p"):
                digital_patch_on = not digital_patch_on
                side_by_side = False
            elif key == ord("s"):
                side_by_side = not side_by_side
                if side_by_side:
                    digital_patch_on = True
            elif key in (ord("+"), ord("=")):
                curr_scale = min(0.35, round(curr_scale + 0.05, 2))
            elif key == ord("-"):
                curr_scale = max(0.15, round(curr_scale - 0.05, 2))
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live Camera Demo for 100x100 Adversarial Patch")
    parser.add_argument("--source", default="0", help="Webcam index (0, 1) or video file path")
    parser.add_argument("--patch-path", default="outputs/patch_100x100_best.pt")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--digital", action="store_true", help="Start with digital patch overlay ON")
    parser.add_argument("--side-by-side", action="store_true", help="Start in Clean vs Patched split view")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_camera_demo(
        source=args.source,
        patch_path=args.patch_path,
        model_name=args.model,
        conf_thresh=args.conf,
        scale_factor=args.scale,
        start_digital_patch=args.digital,
        start_side_by_side=args.side_by_side,
    )
