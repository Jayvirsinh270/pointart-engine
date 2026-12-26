"""Unit tests for Phase 9 hierarchical Scene and independent object-part operations."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from engine.data import Scene
from engine.generation import generate_grid_points
from engine.procedural import build_scene_from_prompt

SVG_NS = "{http://www.w3.org/2000/svg}"


def test_bird_hierarchy_select_edit_and_export_independently(tmp_path: Path) -> None:
    """Bird parts support parent/child queries, non-destructive edits, and part SVG export."""
    grid = generate_grid_points(count=3600, bounds=(0.0, 0.0, 16.0, 9.0))
    scene = build_scene_from_prompt("bird", grid)

    assert isinstance(scene, Scene)
    assert [s.shape_id for s in scene.get_children("body")] == ["wing", "tail", "head"]
    assert [s.shape_id for s in scene.get_children("head")] == ["beak"]
    assert [s.shape_id for s in scene.get_descendants("body")] == [
        "wing",
        "tail",
        "head",
        "beak",
    ]

    # Select & restyle wing without mutating original scene
    selected = scene.select_part("wing").update_part_style("wing", {"fill": "#ff006e"})
    assert selected.selected_part_id == "wing"
    assert selected.get_shape("wing").style["fill"] == "#ff006e"
    assert scene.get_shape("wing").style["fill"] != "#ff006e"

    # Translate head and verify child beak moves with it (including boundary_points)
    orig_beak = selected.get_shape("beak")
    orig_beak_bounds = orig_beak.bounds
    orig_beak_bp = (
        orig_beak.boundary_points.points.copy()
        if orig_beak.boundary_points is not None
        else None
    )
    moved = selected.translate_part("head", dx=1.0, dy=0.5, include_children=True)
    moved_beak = moved.get_shape("beak")
    new_beak_bounds = moved_beak.bounds
    assert new_beak_bounds[0] == pytest.approx(orig_beak_bounds[0] + 1.0)
    assert new_beak_bounds[1] == pytest.approx(orig_beak_bounds[1] + 0.5)
    if orig_beak_bp is not None and moved_beak.boundary_points is not None:
        assert moved_beak.boundary_points.points[:, 0] == pytest.approx(orig_beak_bp[:, 0] + 1.0)
        assert moved_beak.boundary_points.points[:, 1] == pytest.approx(orig_beak_bp[:, 1] + 0.5)

    # Export just the head + beak subtree independently
    head_svg = tmp_path / "bird_head.svg"
    moved.export_part_svg("head", head_svg, include_children=True)
    root = ET.parse(head_svg).getroot()
    paths = root.findall(f".//{SVG_NS}path")
    assert [p.attrib["id"] for p in paths] == ["head", "beak"]


def test_human_hierarchy_and_scene_export(tmp_path: Path) -> None:
    """Human object builds torso + head + arms + legs hierarchy and exports cleanly."""
    grid = generate_grid_points(count=3600, bounds=(0.0, 0.0, 16.0, 9.0))
    scene = build_scene_from_prompt("human", grid)

    torso_children = {s.shape_id for s in scene.get_children("torso")}
    assert torso_children == {"head", "arm_left", "arm_right", "leg_left", "leg_right"}

    full_svg = tmp_path / "human.svg"
    scene.export_scene_svg(full_svg)
    root = ET.parse(full_svg).getroot()
    paths = root.findall(f".//{SVG_NS}path")
    assert len(paths) == 6


def test_scene_validation_errors() -> None:
    """Selecting or querying missing parts raises explicit errors."""
    grid = generate_grid_points(count=400, bounds=(0.0, 0.0, 16.0, 9.0))
    scene = build_scene_from_prompt("star", grid)

    with pytest.raises(ValueError, match="does not exist"):
        scene.select_part("missing_part")

    with pytest.raises(KeyError, match="not found"):
        scene.get_shape("missing_part")
