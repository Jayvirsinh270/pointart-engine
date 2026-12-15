"""Labeled evaluation dataset and accuracy/latency/memory benchmark."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from ai.segmentation import SegmentationBackend


@dataclass(frozen=True)
class EvaluationSample:
    """One labeled test image paired with its ground-truth binary mask."""

    name: str
    image: NDArray[np.uint8]
    ground_truth_mask: NDArray[np.uint8]


@dataclass(frozen=True)
class SegmentationMetrics:
    """Aggregated evaluation metrics for one segmentation backend."""

    backend_name: str
    sample_count: int
    mean_iou: float
    mean_latency_ms: float
    max_peak_memory_mb: float


def compute_mask_iou(
    predicted_mask: NDArray[np.uint8],
    ground_truth_mask: NDArray[np.uint8],
) -> float:
    """Compute Intersection-over-Union (IoU) between two binary masks."""
    pred_fg = predicted_mask > 0
    gt_fg = ground_truth_mask > 0
    intersection = int(np.sum(pred_fg & gt_fg))
    union = int(np.sum(pred_fg | gt_fg))
    if union == 0:
        return 1.0
    return float(intersection / union)


def build_default_evaluation_set() -> list[EvaluationSample]:
    """Build a small deterministic labeled set (clean + shadowed/uneven lighting)."""
    samples: list[EvaluationSample] = []

    # 1. Clean high-contrast circle & rectangle
    gt1 = np.zeros((240, 320), dtype=np.uint8)
    cv2.circle(gt1, (100, 120), 50, 255, thickness=-1)
    cv2.rectangle(gt1, (185, 65), (275, 175), 255, thickness=-1)
    img1 = np.full((240, 320, 3), 245, dtype=np.uint8)
    img1[gt1 > 0] = (25, 25, 25)
    samples.append(EvaluationSample(name="clean_shapes", image=img1, ground_truth_mask=gt1))

    # 2. Uneven lighting / gradient shadow across paper (where global Otsu degrades)
    gt2 = np.zeros((240, 320), dtype=np.uint8)
    cv2.rectangle(gt2, (35, 50), (115, 190), 255, thickness=-1)
    cv2.circle(gt2, (235, 120), 45, 255, thickness=-1)
    xs = np.linspace(255.0, 95.0, 320, dtype=np.float64)[None, :]
    paper_bg = np.broadcast_to(xs, (240, 320)).astype(np.uint8)
    img2 = np.stack((paper_bg, paper_bg, paper_bg), axis=-1)
    # Draw ink darker than local paper background
    ink = np.clip(paper_bg.astype(np.int16) - 85, 0, 255).astype(np.uint8)
    img2[gt2 > 0] = np.stack((ink, ink, ink), axis=-1)[gt2 > 0]
    samples.append(EvaluationSample(name="uneven_lighting", image=img2, ground_truth_mask=gt2))

    return samples


def evaluate_segmenter(
    segmenter: SegmentationBackend,
    samples: Sequence[EvaluationSample],
) -> SegmentationMetrics:
    """Measure mean IoU, mean latency, and max peak memory across labeled samples."""
    if not samples:
        raise ValueError("At least one EvaluationSample is required.")

    ious: list[float] = []
    latencies: list[float] = []
    memories: list[float] = []

    for sample in samples:
        res = segmenter.segment_foreground(sample.image)
        pred_resized = cv2.resize(
            res.mask,
            (sample.ground_truth_mask.shape[1], sample.ground_truth_mask.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        ious.append(compute_mask_iou(pred_resized, sample.ground_truth_mask))
        latencies.append(res.latency_ms)
        memories.append(res.peak_memory_mb)

    return SegmentationMetrics(
        backend_name=segmenter.name,
        sample_count=len(samples),
        mean_iou=float(np.mean(ious)),
        mean_latency_ms=float(np.mean(latencies)),
        max_peak_memory_mb=float(np.max(memories)),
    )
