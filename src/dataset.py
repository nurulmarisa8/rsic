"""Dataset loader for PASCAL VOC XML pedestrian datasets (INRIA Person format)."""

from __future__ import annotations

import glob
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SampleRecord:
    """Metadata for a single annotated image."""

    image_path: str
    xml_path: str
    boxes_xyxy: np.ndarray  # shape [N, 4] in original image pixel coords
    orig_size: Tuple[int, int]  # (width, height)


def parse_voc_person_boxes(xml_path: str) -> Tuple[str, Tuple[int, int], np.ndarray]:
    """Parse PASCAL VOC XML annotation and extract all 'person' bounding boxes."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    filename = root.findtext("filename")
    if not filename:
        raise ValueError(f"Missing <filename> in {xml_path}")

    size_node = root.find("size")
    if size_node is None:
        raise ValueError(f"Missing <size> in {xml_path}")
    width = int(size_node.findtext("width", "0"))
    height = int(size_node.findtext("height", "0"))

    boxes: List[List[float]] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name != "person":
            continue
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = float(bndbox.findtext("xmin", "0"))
        ymin = float(bndbox.findtext("ymin", "0"))
        xmax = float(bndbox.findtext("xmax", "0"))
        ymax = float(bndbox.findtext("ymax", "0"))
        if xmax > xmin and ymax > ymin:
            boxes.append([xmin, ymin, xmax, ymax])

    boxes_arr = (
        np.array(boxes, dtype=np.float32)
        if boxes
        else np.zeros((0, 4), dtype=np.float32)
    )
    return filename, (width, height), boxes_arr


def letterbox_image_and_boxes(
    img_rgb: np.ndarray,
    boxes_xyxy: np.ndarray,
    target_size: int = 640,
    pad_value: int = 114,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize image preserving aspect ratio with gray padding and scale boxes."""
    orig_h, orig_w = img_rgb.shape[:2]
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = (target_size - new_w) / 2.0
    pad_h = (target_size - new_h) / 2.0
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    if padded.shape[0] != target_size or padded.shape[1] != target_size:
        padded = cv2.resize(
            padded, (target_size, target_size), interpolation=cv2.INTER_LINEAR
        )

    scaled_boxes = boxes_xyxy.copy()
    if len(scaled_boxes) > 0:
        scaled_boxes[:, [0, 2]] = scaled_boxes[:, [0, 2]] * scale + left
        scaled_boxes[:, [1, 3]] = scaled_boxes[:, [1, 3]] * scale + top
        scaled_boxes[:, [0, 2]] = np.clip(scaled_boxes[:, [0, 2]], 0, target_size - 1)
        scaled_boxes[:, [1, 3]] = np.clip(scaled_boxes[:, [1, 3]], 0, target_size - 1)

    return padded, scaled_boxes


def load_voc_records(dataset_root: str, split: str) -> List[SampleRecord]:
    """Load all image/annotation pairs for a dataset split ('Train' or 'Test')."""
    ann_dir = os.path.join(dataset_root, split, "Annotations")
    img_dir = os.path.join(dataset_root, split, "JPEGImages")
    xml_paths = sorted(glob.glob(os.path.join(ann_dir, "*.xml")))

    records: List[SampleRecord] = []
    for xml_path in xml_paths:
        filename, orig_size, boxes = parse_voc_person_boxes(xml_path)
        if len(boxes) == 0:
            continue
        img_path = os.path.join(img_dir, filename)
        if not os.path.exists(img_path):
            stem = os.path.splitext(os.path.basename(xml_path))[0]
            candidates = glob.glob(os.path.join(img_dir, f"{stem}.*"))
            if not candidates:
                continue
            img_path = candidates[0]
        records.append(
            SampleRecord(
                image_path=img_path,
                xml_path=xml_path,
                boxes_xyxy=boxes,
                orig_size=orig_size,
            )
        )
    return records


def split_train_val_records(
    records: List[SampleRecord],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[SampleRecord], List[SampleRecord]]:
    """Deterministically split records into train and validation lists."""
    if val_ratio <= 0.0 or len(records) < 2:
        return list(records), []
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(records))
    val_count = max(1, int(round(len(records) * val_ratio)))
    val_idx = set(indices[:val_count].tolist())
    train_recs = [r for i, r in enumerate(records) if i not in val_idx]
    val_recs = [r for i, r in enumerate(records) if i in val_idx]
    return train_recs, val_recs


class INRIAPersonDataset(Dataset):
    """PyTorch Dataset returning letterboxed RGB tensors [3, S, S] and person boxes."""

    def __init__(
        self,
        dataset_root: str = "dataset",
        split: str = "Train",
        img_size: int = 640,
        max_samples: int | None = None,
        records: List[SampleRecord] | None = None,
    ) -> None:
        self.img_size = img_size
        self.records = (
            list(records) if records is not None else load_voc_records(dataset_root, split)
        )
        if max_samples is not None:
            self.records = self.records[:max_samples]
        if not self.records:
            raise RuntimeError(f"No valid person samples found in {dataset_root}/{split}")
            self.records = self.records[:max_samples]
        if not self.records:
            raise RuntimeError(f"No valid person samples found in {dataset_root}/{split}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        bgr = cv2.imread(rec.image_path)
        if bgr is None:
            raise FileNotFoundError(f"Failed to load image: {rec.image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        padded, boxes = letterbox_image_and_boxes(
            rgb, rec.boxes_xyxy, target_size=self.img_size
        )
        img_tensor = torch.from_numpy(padded).permute(2, 0, 1).float() / 255.0
        boxes_tensor = torch.from_numpy(boxes).float()
        return img_tensor, boxes_tensor


def collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Stack image tensors into [B, 3, H, W] and keep variable-length box lists."""
    imgs = torch.stack([item[0] for item in batch], dim=0)
    boxes = [item[1] for item in batch]
    return imgs, boxes
