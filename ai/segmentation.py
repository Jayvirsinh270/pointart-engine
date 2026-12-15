"""Foreground segmentation backends behind a small, replaceable interface."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.geometry.boundaries import BoundaryResult, extract_mask_contours
from engine.image.preprocessing import extract_foreground_mask, normalize_sketch


@dataclass(frozen=True)
class SegmentationResult:
    """Output of a foreground segmentation backend with runtime telemetry."""

    mask: NDArray[np.uint8]
    backend_name: str
    latency_ms: float
    peak_memory_mb: float
    metadata: dict[str, Any] = field(default_factory=dict)


class SegmentationBackend(Protocol):
    """Protocol for replaceable foreground segmentation models."""

    @property
    def name(self) -> str: ...

    def segment_foreground(self, image: ArrayLike) -> SegmentationResult: ...


def _measure_segmentation(
    fn: callable,
    backend_name: str,
    metadata: dict[str, Any],
) -> SegmentationResult:
    """Run a segmentation callable while measuring wall-clock latency and peak memory."""
    tracemalloc.start()
    start = time.perf_counter()
    try:
        mask = fn()
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    return SegmentationResult(
        mask=mask,
        backend_name=backend_name,
        latency_ms=elapsed_ms,
        peak_memory_mb=peak_bytes / (1024.0 * 1024.0),
        metadata=metadata,
    )


class OtsuBaselineSegmenter:
    """Deterministic global Otsu thresholding baseline (no ML required)."""

    def __init__(self, *, dark_foreground: bool = True, max_dimension: int = 512) -> None:
        self._dark_foreground = dark_foreground
        self._max_dimension = max_dimension

    @property
    def name(self) -> str:
        return "otsu_baseline"

    def segment_foreground(self, image: ArrayLike) -> SegmentationResult:
        def _run() -> NDArray[np.uint8]:
            gray = normalize_sketch(image, max_dimension=self._max_dimension, blur_kernel=5)
            return extract_foreground_mask(
                gray,
                method="otsu",
                dark_foreground=self._dark_foreground,
            )

        return _measure_segmentation(
            _run,
            self.name,
            {"dark_foreground": self._dark_foreground},
        )


class AdaptiveSketchSegmenter:
    """Illumination-normalized segmentation for unevenly lit sketches and silhouettes."""

    def __init__(
        self,
        *,
        bg_sigma: float = 45.0,
        dark_foreground: bool = True,
        max_dimension: int = 512,
    ) -> None:
        if bg_sigma <= 0:
            raise ValueError(f"bg_sigma must be positive, got {bg_sigma}.")
        self._bg_sigma = float(bg_sigma)
        self._dark_foreground = dark_foreground
        self._max_dimension = max_dimension

    @property
    def name(self) -> str:
        return "adaptive_illumination"

    def segment_foreground(self, image: ArrayLike) -> SegmentationResult:
        def _run() -> NDArray[np.uint8]:
            gray = normalize_sketch(image, max_dimension=self._max_dimension, blur_kernel=5)
            # Estimate smooth background illumination (morphological close removes dark strokes first)
            close_size = max(15, int(self._bg_sigma) | 1)
            bg_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (close_size, close_size)
            )
            bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, bg_kernel)
            bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=self._bg_sigma)
            normalized = np.clip(
                (gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0,
                0,
                255,
            ).astype(np.uint8)
            return extract_foreground_mask(
                normalized,
                method="otsu",
                dark_foreground=self._dark_foreground,
            )

        return _measure_segmentation(
            _run,
            self.name,
            {"bg_sigma": self._bg_sigma, "dark_foreground": self._dark_foreground},
        )


class TorchDeepLabSegmenter:
    """Lazy-loaded pretrained PyTorch DeepLabV3-MobileNetV3 foreground segmenter.

    Only imports ``torch`` and ``torchvision`` when ``segment_foreground`` is called.
    """

    def __init__(self, *, max_dimension: int = 512) -> None:
        self._max_dimension = max_dimension
        self._model = None
        self._transforms = None

    @property
    def name(self) -> str:
        return "torch_deeplabv3_mobilenet_v3"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch  # noqa: F401
            from torchvision.models.segmentation import (
                DeepLabV3_MobileNet_V3_Large_Weights,
                deeplabv3_mobilenet_v3_large,
            )
        except ImportError as exc:
            raise ImportError(
                "PyTorch and torchvision are required for TorchDeepLabSegmenter. "
                "The deterministic engine remains fully usable without them."
            ) from exc

        weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
        model = deeplabv3_mobilenet_v3_large(weights=weights)
        model.eval()
        self._model = model
        self._transforms = weights.transforms()

    def segment_foreground(self, image: ArrayLike) -> SegmentationResult:
        self._ensure_loaded()
        import torch
        from PIL import Image

        arr = np.asarray(image, dtype=np.uint8)
        if arr.ndim == 2:
            arr = np.stack((arr, arr, arr), axis=-1)

        def _run() -> NDArray[np.uint8]:
            pil_img = Image.fromarray(arr[:, :, :3])
            input_tensor = self._transforms(pil_img).unsqueeze(0)
            with torch.no_grad():
                output = self._model(input_tensor)["out"][0]
            pred_classes = output.argmax(0).cpu().numpy()
            # Class 0 in COCO/VOC is background; any non-zero class is foreground.
            fg_mask = (pred_classes > 0).astype(np.uint8) * 255
            return cv2.resize(
                fg_mask,
                (arr.shape[1], arr.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        return _measure_segmentation(_run, self.name, {"max_dimension": self._max_dimension})


def segment_to_shapes(
    seg_result: SegmentationResult,
    *,
    min_area: float = 25.0,
) -> BoundaryResult:
    """Pass a segmentation mask to the geometry engine to extract validated Shapes."""
    return extract_mask_contours(seg_result.mask, min_area=min_area, flip_y=True)
