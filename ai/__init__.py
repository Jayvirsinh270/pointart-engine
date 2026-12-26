"""Optional intelligence layer (ML-assisted segmentation and evaluation)."""

from ai.cutout import (
    SUPPORTED_CUTOUT_MODELS,
    SmartCutoutAvailability,
    check_smart_cutout_availability,
    predict_smart_foreground_mask,
)
from ai.evaluation import EvaluationSample, SegmentationMetrics, evaluate_segmenter
from ai.importance import ImportanceMapResult, SubjectPriorityDetector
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
    "ImportanceMapResult",
    "ModelAvailability",
    "OtsuBaselineSegmenter",
    "SUPPORTED_CUTOUT_MODELS",
    "SegmentationBackend",
    "SegmentationMetrics",
    "SegmentationResult",
    "SmartCutoutAvailability",
    "SubjectPriorityDetector",
    "TorchDeepLabSegmenter",
    "check_smart_cutout_availability",
    "check_torch_availability",
    "evaluate_segmenter",
    "predict_smart_foreground_mask",
    "segment_to_shapes",
]
