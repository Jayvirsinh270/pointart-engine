"""Optional intelligence layer (ML-assisted segmentation and evaluation)."""

from ai.evaluation import EvaluationSample, SegmentationMetrics, evaluate_segmenter
from ai.model_manager import ModelAvailability, check_torch_availability
from ai.segmentation import (
    AdaptiveSketchSegmenter,
    OtsuBaselineSegmenter,
    SegmentationBackend,
    SegmentationResult,
    TorchDeepLabSegmenter,
    segment_to_shapes,
)

__all__ = [
    "AdaptiveSketchSegmenter",
    "EvaluationSample",
    "ModelAvailability",
    "OtsuBaselineSegmenter",
    "SegmentationBackend",
    "SegmentationMetrics",
    "SegmentationResult",
    "TorchDeepLabSegmenter",
    "check_torch_availability",
    "evaluate_segmenter",
    "segment_to_shapes",
]
