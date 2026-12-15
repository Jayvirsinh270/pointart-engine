"""Unit tests for procedural object-part builders and prompt pipeline."""

import pytest

from engine.generation import generate_grid_points
from engine.pipeline import PipelineConfig, run_prompt_pipeline
from engine.procedural import build_object_on_point_set, supported_objects


@pytest.mark.parametrize("object_name", supported_objects())
def test_all_supported_objects_build_valid_shapes_on_grid(object_name: str) -> None:
    """Every supported object builds valid part Shapes and labels grid dots."""
    grid = generate_grid_points(count=1000, bounds=(0.0, 0.0, 16.0, 9.0))
    clusters, graph, shapes = build_object_on_point_set(object_name, grid)

    assert len(shapes) >= 1
    assert all(shape.is_valid for shape in shapes)
    assert clusters.cluster_count >= 1
    assert clusters.noise_count > 0
    assert len(clusters.point_set) == 1000
    assert graph.edge_count > 0

    # Verify every shape vertex snaps directly onto an actual dot in the grid.
    grid_coords = {
        (round(float(x), 8), round(float(y), 8)) for x, y in grid.points
    }
    for shape in shapes:
        for vx, vy in shape.exterior_arrays()[0]:
            assert (round(float(vx), 8), round(float(vy), 8)) in grid_coords


def test_natural_phrasing_and_multi_object_prompt() -> None:
    """Natural phrasing and multi-object prompts arrange parts side-by-side."""
    res = run_prompt_pipeline("Draw a house and a tree", PipelineConfig(point_count=1000))
    assert len(res.cleaned_shapes) == 8  # 5 house parts + 3 tree parts
    assert all(shape.is_valid for shape in res.cleaned_shapes)
    assert res.cluster_result.cluster_count >= 6


def test_prompt_validation_errors() -> None:
    """Empty or unknown prompts raise clear ValueError messages."""
    grid = generate_grid_points(count=100, bounds=(0.0, 0.0, 16.0, 9.0))

    with pytest.raises(ValueError, match="Please enter"):
        build_object_on_point_set("   ", grid)

    with pytest.raises(ValueError, match="Could not match"):
        build_object_on_point_set("spaceship", grid)
