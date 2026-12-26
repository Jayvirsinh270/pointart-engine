"""Sketch and raster image processing for PointArt Engine."""

from engine.image.contours import SketchExtractionResult, sketch_to_contours
from engine.image.cutout import (
    PhotoCutoutResult,
    extract_photo_cutout,
    render_laser_preview,
)
from engine.image.plaque import WoodPlaqueResult, generate_wood_plaque
from engine.image.preprocessing import (
    extract_foreground_mask,
    load_sketch_image,
    normalize_sketch,
)

__all__ = [
    "PhotoCutoutResult",
    "SketchExtractionResult",
    "WoodPlaqueResult",
    "extract_foreground_mask",
    "extract_photo_cutout",
    "generate_wood_plaque",
    "load_sketch_image",
    "normalize_sketch",
    "render_laser_preview",
    "sketch_to_contours",
]
