"""Pretrained subject, face, and feature priority mapping for PointMesh sampling."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

from ai.model_manager import check_torch_availability


@dataclass(frozen=True)
class ImportanceMapResult:
    """Spatial priority map boosting point density on faces and foreground subjects.

    Attributes:
        priority_map: 2D float32 array with values >= 1.0 (1.0 = baseline).
        face_boxes: Detected ``(x, y, w, h)`` face bounding boxes in pixel coordinates.
        eye_boxes: Detected ``(x, y, w, h)`` eye bounding boxes in pixel coordinates.
        backend_name: Identifier of the detector backend used.
        latency_ms: Execution time in milliseconds.
        metadata: Additional diagnostic details.
    """

    priority_map: NDArray[np.float32]
    face_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    eye_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    backend_name: str = "opencv_face_saliency"
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def _smooth_box_boost(
    priority: NDArray[np.float32],
    box: tuple[int, int, int, int],
    boost_value: float,
) -> None:
    """Apply a smooth elliptical Gaussian priority boost inside ``box`` (in-place)."""
    x, y, w, h = box
    height, width = priority.shape
    cx = x + w * 0.5
    cy = y + h * 0.5
    rx = max(w * 0.55, 1.0)
    ry = max(h * 0.55, 1.0)

    x0 = max(0, int(cx - rx * 1.5))
    x1 = min(width, int(cx + rx * 1.5) + 1)
    y0 = max(0, int(cy - ry * 1.5))
    y1 = min(height, int(cy + ry * 1.5) + 1)
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist_sq = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    falloff = np.exp(-0.8 * dist_sq).astype(np.float32)
    region_boost = 1.0 + (boost_value - 1.0) * falloff
    priority[y0:y1, x0:x1] = np.maximum(priority[y0:y1, x0:x1], region_boost)


def _compute_color_saliency(rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Compute a fast center-surround CIELAB color saliency map in [0, 1]."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    blurred = cv2.GaussianBlur(lab, (0, 0), sigmaX=max(rgb.shape[:2]) * 0.04)
    mean_lab = np.mean(lab, axis=(0, 1), keepdims=True)
    diff = np.linalg.norm(blurred - mean_lab, axis=2)
    max_val = float(np.max(diff))
    if max_val <= 1e-6:
        return np.zeros(rgb.shape[:2], dtype=np.float32)
    return (diff / max_val).astype(np.float32)


class SubjectPriorityDetector:
    """Pretrained face/eye + saliency (and optional PyTorch) importance predictor."""

    def __init__(
        self,
        *,
        face_boost: float = 3.5,
        eye_boost: float = 5.0,
        saliency_boost: float = 2.0,
        use_torch_if_available: bool = False,
    ) -> None:
        self._face_boost = float(face_boost)
        self._eye_boost = float(eye_boost)
        self._saliency_boost = float(saliency_boost)
        self._use_torch = bool(use_torch_if_available)

        self._face_cascade = None
        self._eye_cascade = None
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is None and hasattr(cv2, "objdetect"):
            cascade_cls = getattr(cv2.objdetect, "CascadeClassifier", None)
        cascades_data = getattr(cv2, "data", None)
        cascades_dir = getattr(cascades_data, "haarcascades", "") if cascades_data else ""

        if cascade_cls is not None and cascades_dir:
            face_cascade = cascade_cls(cascades_dir + "haarcascade_frontalface_default.xml")
            eye_cascade = cascade_cls(cascades_dir + "haarcascade_eye.xml")
            if not face_cascade.empty():
                self._face_cascade = face_cascade
            if not eye_cascade.empty():
                self._eye_cascade = eye_cascade

    def predict(self, image: ArrayLike) -> ImportanceMapResult:
        """Compute a spatial importance map for an RGB image."""
        start = time.perf_counter()
        arr = np.asarray(image)
        if arr.ndim == 2:
            rgb = np.stack((arr, arr, arr), axis=-1).astype(np.uint8, copy=False)
        elif arr.ndim == 3 and arr.shape[2] in (3, 4):
            rgb = arr[:, :, :3].astype(np.uint8, copy=False)
        else:
            raise ValueError(
                f"image must be 2D grayscale or 3D RGB/RGBA, got shape {arr.shape}."
            )

        height, width = rgb.shape[:2]
        # Run saliency & Haar face detection on a <= 320px proxy (~50x faster, same priority map)
        max_side = max(height, width)
        if max_side > 320:
            scale = 320.0 / float(max_side)
            proc_w = max(32, int(round(width * scale)))
            proc_h = max(32, int(round(height * scale)))
            proc_rgb = cv2.resize(rgb, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        else:
            proc_w, proc_h = width, height
            proc_rgb = rgb

        prev_threads = cv2.getNumThreads()
        cv2.setNumThreads(2)
        try:
            priority_small = np.ones((proc_h, proc_w), dtype=np.float32)

            # 1. Foreground color saliency boost (helps birds, cars, trees, objects)
            saliency = _compute_color_saliency(proc_rgb)
            priority_small = np.maximum(
                priority_small,
                1.0 + (self._saliency_boost - 1.0) * saliency,
            )

            # 2. Pretrained Haar face & eye detection (helps human portraits)
            gray = cv2.cvtColor(proc_rgb, cv2.COLOR_RGB2GRAY)
            face_boxes: list[tuple[int, int, int, int]] = []
            eye_boxes: list[tuple[int, int, int, int]] = []
            inv_scale_x = width / float(proc_w)
            inv_scale_y = height / float(proc_h)

            if self._face_cascade is not None:
                min_face = max(20, min(proc_h, proc_w) // 10)
                faces = self._face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=4,
                    minSize=(min_face, min_face),
                )
                for fx, fy, fw, fh in faces:
                    box = (int(fx), int(fy), int(fw), int(fh))
                    face_boxes.append(
                        (
                            int(round(fx * inv_scale_x)),
                            int(round(fy * inv_scale_y)),
                            int(round(fw * inv_scale_x)),
                            int(round(fh * inv_scale_y)),
                        )
                    )
                    _smooth_box_boost(priority_small, box, self._face_boost)

                    if self._eye_cascade is not None:
                        roi_gray = gray[fy : fy + int(fh * 0.65), fx : fx + fw]
                        eyes = self._eye_cascade.detectMultiScale(
                            roi_gray,
                            scaleFactor=1.1,
                            minNeighbors=3,
                            minSize=(max(8, fw // 10), max(8, fh // 10)),
                        )
                        for ex, ey, ew, eh in eyes:
                            eye_box = (int(fx + ex), int(fy + ey), int(ew), int(eh))
                            eye_boxes.append(
                                (
                                    int(round((fx + ex) * inv_scale_x)),
                                    int(round((fy + ey) * inv_scale_y)),
                                    int(round(ew * inv_scale_x)),
                                    int(round(eh * inv_scale_y)),
                                )
                            )
                            _smooth_box_boost(priority_small, eye_box, self._eye_boost)

            if (proc_w, proc_h) != (width, height):
                priority = cv2.resize(
                    priority_small,
                    (width, height),
                    interpolation=cv2.INTER_LINEAR,
                )
            else:
                priority = priority_small
        finally:
            cv2.setNumThreads(prev_threads)

        backend_name = "opencv_face_saliency"
        if self._use_torch and check_torch_availability().can_run_torch_segmentation:
            from ai.segmentation import TorchDeepLabSegmenter

            seg_res = TorchDeepLabSegmenter().segment_foreground(rgb)
            fg = (seg_res.mask > 0).astype(np.float32)
            fg_smooth = cv2.GaussianBlur(fg, (15, 15), 0)
            priority = np.maximum(priority, 1.0 + 2.5 * fg_smooth)
            backend_name = "torch_deeplab_plus_face"

        latency_ms = (time.perf_counter() - start) * 1000.0
        return ImportanceMapResult(
            priority_map=priority,
            face_boxes=face_boxes,
            eye_boxes=eye_boxes,
            backend_name=backend_name,
            latency_ms=latency_ms,
            metadata={
                "image_size": [int(width), int(height)],
                "max_priority": float(np.max(priority)),
            },
        )
