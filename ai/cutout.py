"""Optional local ONNX foreground cutout backend (rembg / IS-Net / U2-Net).

Runs 100% locally on CPU after the one-time model download and gracefully reports
unavailability when ``rembg`` / ``onnxruntime`` are not installed.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

SUPPORTED_CUTOUT_MODELS: tuple[str, ...] = (
    "isnet-general-use",
    "isnet-anime",
    "u2net",
)

_SESSION_CACHE: dict[str, Any] = {}


@dataclass(frozen=True)
class SmartCutoutAvailability:
    """Status of optional local ONNX cutout dependencies."""

    rembg_installed: bool
    onnxruntime_installed: bool

    @property
    def is_available(self) -> bool:
        return self.rembg_installed and self.onnxruntime_installed


def check_smart_cutout_availability() -> SmartCutoutAvailability:
    """Check whether ``rembg`` and ``onnxruntime`` are importable without loading them."""
    return SmartCutoutAvailability(
        rembg_installed=importlib.util.find_spec("rembg") is not None,
        onnxruntime_installed=importlib.util.find_spec("onnxruntime") is not None,
    )


def _get_session(model_name: str) -> Any:
    if model_name in _SESSION_CACHE:
        return _SESSION_CACHE[model_name]
    from rembg import new_session

    session = new_session(model_name)
    _SESSION_CACHE[model_name] = session
    return session


def predict_smart_foreground_mask(
    image: ArrayLike,
    *,
    model_name: str = "isnet-general-use",
    alpha_threshold: int = 128,
) -> NDArray[np.uint8]:
    """Predict a clean binary foreground mask ``(H, W)`` (0 or 255) using local ONNX.

    Args:
        image: RGB/RGBA uint8 image array.
        model_name: ONNX model identifier (``isnet-general-use``, ``isnet-anime``, ``u2net``).
        alpha_threshold: Alpha cutoff in ``[1, 254]`` to binarize soft hair/edge matte.

    Returns:
        Binary uint8 mask of shape ``(H, W)`` with values 0 (background) or 255 (foreground).
    """
    if model_name not in SUPPORTED_CUTOUT_MODELS:
        raise ValueError(
            f"Unsupported cutout model {model_name!r}; expected one of {SUPPORTED_CUTOUT_MODELS}."
        )
    if not (1 <= int(alpha_threshold) <= 254):
        raise ValueError(f"alpha_threshold must be in [1, 254], got {alpha_threshold!r}.")

    avail = check_smart_cutout_availability()
    if not avail.is_available:
        raise ImportError(
            "Smart AI Cutout requires 'rembg' and 'onnxruntime'. "
            "Install them or use the built-in GrabCut fallback."
        )

    from PIL import Image
    from rembg import remove

    arr = np.asarray(image)
    if arr.ndim == 2:
        rgb = np.stack((arr, arr, arr), axis=-1).astype(np.uint8, copy=False)
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        rgb = arr[:, :, :3].astype(np.uint8, copy=False)
    else:
        raise ValueError(f"Expected 2D/3D RGB(A) image, got shape {arr.shape}.")

    height, width = rgb.shape[:2]
    session = _get_session(model_name)
    pil_in = Image.fromarray(rgb)
    # Ask rembg for the raw alpha matte directly (faster & cleaner than compositing).
    mask_img = remove(
        pil_in,
        session=session,
        only_mask=True,
        post_process_mask=True,
    )
    matte = np.asarray(mask_img, dtype=np.uint8)
    if matte.ndim == 3:
        matte = matte[:, :, 0]
    if matte.shape != (height, width):
        matte = cv2.resize(matte, (width, height), interpolation=cv2.INTER_LINEAR)

    return np.where(matte >= int(alpha_threshold), 255, 0).astype(np.uint8)
