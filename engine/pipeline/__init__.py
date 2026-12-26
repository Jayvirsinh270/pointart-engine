"""Orchestrated geometry processing pipeline for PointArt Engine."""

from engine.pipeline.processor import (
    PipelineConfig,
    PipelineResult,
    process_point_set,
    run_centerline_pipeline,
    run_combined_pipeline,
    run_image_mesh_pipeline,
    run_outline_pipeline,
    run_photo_cutout_pipeline,
    run_plaque_pipeline,
    run_point_pipeline,
    run_prompt_pipeline,
    run_sketch_pipeline,
)

__all__ = [
    "PipelineConfig",
    "PipelineResult",
    "process_point_set",
    "run_centerline_pipeline",
    "run_combined_pipeline",
    "run_image_mesh_pipeline",
    "run_outline_pipeline",
    "run_photo_cutout_pipeline",
    "run_plaque_pipeline",
    "run_point_pipeline",
    "run_prompt_pipeline",
    "run_sketch_pipeline",
]
