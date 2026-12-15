"""Image loading, normalization, and foreground mask extraction for sketches."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray
from PIL import Image, ImageOps


def load_sketch_image(path: str | Path) -> NDArray[np.uint8]:
    """Load an image file as an RGB uint8 NumPy array using Pillow.

    Applies EXIF orientation if present so rotated phone photos load upright.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Sketch image not found: {source}")

    with Image.open(source) as img:
        oriented = ImageOps.exif_transpose(img)
        rgb = oriented.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def normalize_sketch(
    image: ArrayLike,
    *,
    max_dimension: int = 800,
    blur_kernel: int = 5,
) -> NDArray[np.uint8]:
    """Convert an image to a normalized, optionally denoised uint8 grayscale array.

    Args:
        image: 2D grayscale or 3D RGB/RGBA image array.
        max_dimension: Resize proportionally if ``max(height, width) > max_dimension``.
        blur_kernel: Odd Gaussian blur kernel size (0 or 1 disables blurring).

    Returns:
        Normalized 2D uint8 grayscale array.
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        gray = arr.astype(np.uint8, copy=True)
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        rgb = arr[:, :, :3].astype(np.uint8, copy=False)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError(
            f"image must be 2D grayscale or 3D RGB/RGBA, got shape {arr.shape}."
        )

    if gray.size == 0:
        raise ValueError("image must not be empty.")
    if isinstance(max_dimension, bool) or not isinstance(max_dimension, int) or max_dimension < 1:
        raise ValueError(f"max_dimension must be an integer >= 1, got {max_dimension!r}.")
    if isinstance(blur_kernel, bool) or not isinstance(blur_kernel, int) or blur_kernel < 0:
        raise ValueError(f"blur_kernel must be a non-negative integer, got {blur_kernel!r}.")
    if blur_kernel > 1 and blur_kernel % 2 == 0:
        raise ValueError(f"blur_kernel must be odd when > 1, got {blur_kernel}.")

    height, width = gray.shape
    longest = max(height, width)
    if longest > max_dimension:
        scale = max_dimension / float(longest)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if blur_kernel > 1:
        gray = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)

    return gray


def extract_foreground_mask(
    gray_image: ArrayLike,
    *,
    method: str = "otsu",
    dark_foreground: bool = True,
    threshold: int = 128,
    canny_low: int = 50,
    canny_high: int = 150,
    close_kernel_size: int = 3,
) -> NDArray[np.uint8]:
    """Extract a binary uint8 foreground mask (0 or 255) from a grayscale sketch.

    Args:
        gray_image: 2D grayscale uint8 image.
        method: ``"otsu"``, ``"fixed"``, or ``"canny"``.
        dark_foreground: When True (e.g. dark ink on light paper), invert threshold
            so dark strokes become foreground (255).
        threshold: Pixel threshold in ``[0, 255]`` for ``method="fixed"``.
        canny_low: Lower hysteresis threshold for ``method="canny"``.
        canny_high: Upper hysteresis threshold for ``method="canny"``.
        close_kernel_size: Morphological closing kernel size (> 1 bridges tiny gaps).

    Returns:
        2D uint8 binary mask with values ``0`` (background) and ``255`` (foreground).
    """
    gray = np.asarray(gray_image)
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError(
            f"gray_image must be a non-empty 2D array, got shape {gray.shape}."
        )
    gray_u8 = gray.astype(np.uint8, copy=False)

    if method == "otsu":
        flag = cv2.THRESH_BINARY_INV if dark_foreground else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray_u8, 0, 255, flag | cv2.THRESH_OTSU)
    elif method == "fixed":
        if not (0 <= threshold <= 255):
            raise ValueError(f"threshold must be in [0, 255], got {threshold}.")
        flag = cv2.THRESH_BINARY_INV if dark_foreground else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray_u8, threshold, 255, flag)
    elif method == "canny":
        mask = cv2.Canny(gray_u8, canny_low, canny_high)
    else:
        raise ValueError(
            f"Unsupported mask method {method!r}; expected 'otsu', 'fixed', or 'canny'."
        )

    if close_kernel_size > 1:
        kernel = np.ones((close_kernel_size, close_kernel_size), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask
