"""Phase 8 benchmark: evaluate segmentation accuracy (IoU), latency, and memory."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai import (
    AdaptiveSketchSegmenter,
    OtsuBaselineSegmenter,
    TorchDeepLabSegmenter,
    check_torch_availability,
    evaluate_segmenter,
    segment_to_shapes,
)
from ai.evaluation import build_default_evaluation_set


def main() -> None:
    """Run segmentation evaluation and verify mask-to-Shape geometry conversion."""
    avail = check_torch_availability()
    print(
        f"Optional ML availability: torch={avail.torch_installed}, "
        f"torchvision={avail.torchvision_installed}, "
        f"onnxruntime={avail.onnxruntime_installed}"
    )

    samples = build_default_evaluation_set()
    backends = [
        OtsuBaselineSegmenter(),
        AdaptiveSketchSegmenter(bg_sigma=45.0),
    ]
    if avail.can_run_torch_segmentation:
        backends.append(TorchDeepLabSegmenter())

    for backend in backends:
        metrics = evaluate_segmenter(backend, samples)
        print(
            f"[{metrics.backend_name}] samples={metrics.sample_count} | "
            f"mean_IoU={metrics.mean_iou:.3f} | "
            f"latency={metrics.mean_latency_ms:.2f} ms | "
            f"peak_mem={metrics.max_peak_memory_mb:.2f} MB"
        )

    # Verify converting segmented mask into validated geometry Shapes
    sample = samples[1]  # uneven lighting sketch
    seg = backends[1].segment_foreground(sample.image)
    boundary_res = segment_to_shapes(seg, min_area=50.0)
    print(
        f"Converted '{sample.name}' mask into {len(boundary_res.shapes)} validated Shape(s)."
    )


if __name__ == "__main__":
    main()
