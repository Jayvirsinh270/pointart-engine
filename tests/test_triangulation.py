"""Unit tests for detail-aware image sampling and Delaunay PointMesh reconstruction."""

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from engine.export import export_point_mesh_to_svg
from engine.geometry import (
    PointMesh,
    image_to_point_mesh,
    rasterize_smooth_point_mesh,
    sample_detail_points_from_image,
)

SVG_NS = "{http://www.w3.org/2000/svg}"


def test_detail_sampling_concentrates_points_near_edges() -> None:
    """High edge_weight places more points near edges than in uniform regions."""
    img = np.full((120, 200, 3), 240, dtype=np.uint8)
    # Sharp dark square on the left half; right half is completely flat
    cv2.rectangle(img, (25, 25), (75, 95), (15, 15, 15), thickness=-1)

    ps = sample_detail_points_from_image(
        img,
        point_count=600,
        edge_weight=0.9,
        border_anchors_per_side=4,
        seed=42,
    )
    assert len(ps) == 600
    assert ps.coordinate_system == "cartesian_2d"

    left_count = int(np.sum(ps.points[:, 0] < 100.0))
    right_count = int(np.sum(ps.points[:, 0] >= 100.0))
    assert left_count > right_count


def test_image_to_point_mesh_reconstructs_colors_and_bounds(tmp_path: Path) -> None:
    """image_to_point_mesh covers full image bounds and samples region colors accurately."""
    img = np.zeros((100, 160, 3), dtype=np.uint8)
    img[:, :80] = (220, 30, 30)   # Red left half
    img[:, 80:] = (30, 60, 220)   # Blue right half
    img_path = tmp_path / "split.png"
    Image.fromarray(img).save(img_path)

    mesh = image_to_point_mesh(img_path, point_count=400, seed=7)
    assert isinstance(mesh, PointMesh)
    assert mesh.image_size == (160, 100)
    assert mesh.triangle_count > 500
    assert mesh.point_set.bounds == pytest.approx((0.0, 0.0, 159.0, 99.0))

    # Left-side triangles should be predominantly red; right-side predominantly blue.
    pts = mesh.point_set.points
    centroids_x = np.mean(pts[mesh.triangles, 0], axis=1)
    left_colors = mesh.face_colors[centroids_x < 70.0]
    right_colors = mesh.face_colors[centroids_x > 90.0]
    assert np.mean(left_colors[:, 0]) > 180.0
    assert np.mean(right_colors[:, 2]) > 180.0


def test_point_mesh_move_point_is_non_destructive() -> None:
    """Moving a vertex returns a new PointMesh without mutating the original."""
    img = np.full((60, 80, 3), 180, dtype=np.uint8)
    mesh = image_to_point_mesh(img, point_count=80, seed=1)

    orig_x = float(mesh.point_set.points[10, 0])
    orig_y = float(mesh.point_set.points[10, 1])

    moved = mesh.move_point(10, orig_x + 5.0, orig_y - 3.0)
    assert float(moved.point_set.points[10, 0]) == pytest.approx(orig_x + 5.0)
    assert float(moved.point_set.points[10, 1]) == pytest.approx(orig_y - 3.0)
    assert float(mesh.point_set.points[10, 0]) == pytest.approx(orig_x)
    assert np.array_equal(moved.triangles, mesh.triangles)


def test_export_point_mesh_to_svg_round_trip(tmp_path: Path) -> None:
    """PointMesh exports as valid SVG polygon triangles that reopen cleanly."""
    img = np.full((80, 120, 3), 200, dtype=np.uint8)
    cv2.circle(img, (60, 40), 20, (20, 140, 220), thickness=-1)
    mesh = image_to_point_mesh(img, point_count=150, seed=3)

    svg_path = tmp_path / "mesh.svg"
    export_point_mesh_to_svg(mesh, svg_path)
    assert svg_path.exists()

    root = ET.parse(svg_path).getroot()
    polygons = root.findall(f".//{SVG_NS}polygon")
    assert len(polygons) == mesh.triangle_count
    assert root.attrib["viewBox"] == "0 0 120 80"


def test_point_mesh_validation_errors() -> None:
    """Invalid point_count, edge_weight, or out-of-range move_point raise errors."""
    img = np.full((40, 40, 3), 100, dtype=np.uint8)
    with pytest.raises(ValueError, match="point_count"):
        sample_detail_points_from_image(img, point_count=5)

    with pytest.raises(ValueError, match="edge_weight"):
        sample_detail_points_from_image(img, point_count=50, edge_weight=1.5)

    mesh = image_to_point_mesh(img, point_count=40, seed=1)
    with pytest.raises(IndexError):
        mesh.move_point(9999, 1.0, 1.0)

    with pytest.raises(ValueError, match="refinement_passes"):
        image_to_point_mesh(img, point_count=40, refinement_passes=-1)


def test_cielab_detects_isoluminant_color_boundary() -> None:
    """CIELAB edge sampling detects color boundaries even with equal luminance."""
    # Red (220, 40, 40) and Green (40, 125, 40) have nearly identical grayscale brightness.
    img = np.full((120, 200, 3), (220, 40, 40), dtype=np.uint8)
    cv2.rectangle(img, (25, 25), (75, 95), (40, 125, 40), thickness=-1)

    ps = sample_detail_points_from_image(
        img,
        point_count=500,
        edge_weight=0.92,
        border_anchors_per_side=4,
        seed=42,
    )
    left_count = int(np.sum(ps.points[:, 0] < 100.0))
    right_count = int(np.sum(ps.points[:, 0] >= 100.0))
    assert left_count > right_count


def test_adaptive_refinement_improves_detail_focus() -> None:
    """Adaptive refinement allocates extra vertices to high-variance image regions."""
    img = np.full((140, 220, 3), 230, dtype=np.uint8)
    # Left half has fine checkerboard/stripe details; right half is completely flat
    for y in range(20, 120, 12):
        cv2.line(img, (15, y), (95, y), (20, 20, 20), thickness=3)
    cv2.circle(img, (55, 70), 22, (200, 40, 40), thickness=-1)

    refined = image_to_point_mesh(
        img,
        point_count=600,
        refinement_passes=2,
        seed=42,
    )
    assert refined.metadata["refinement_passes"] == 2
    pts = refined.point_set.points
    left_pts = int(np.sum(pts[:, 0] < 110.0))
    right_pts = int(np.sum(pts[:, 0] >= 110.0))
    assert left_pts > right_pts * 1.5


def test_point_mesh_warp_points_proportional_falloff() -> None:
    """warp_points moves nearby points smoothly with cosine falloff and leaves far points untouched."""
    img = np.full((100, 160, 3), 180, dtype=np.uint8)
    mesh = image_to_point_mesh(img, point_count=200, seed=5)
    orig_pts = mesh.point_set.points

    warped, affected = mesh.warp_points(80.0, 50.0, dx=10.0, dy=-6.0, radius=30.0)
    assert len(affected) > 1
    dists = np.hypot(orig_pts[:, 0] - 80.0, orig_pts[:, 1] - 50.0)
    outside = dists >= 30.0
    assert np.allclose(warped.point_set.points[outside], orig_pts[outside])
    assert not np.allclose(warped.point_set.points[affected], orig_pts[affected])
    # Original mesh remains untouched
    assert np.array_equal(mesh.point_set.points, orig_pts)


def test_rasterize_smooth_point_mesh_produces_rgb_image() -> None:
    """Smooth Gouraud rasterizer produces an RGB uint8 image from point_colors."""
    img = np.zeros((90, 140, 3), dtype=np.uint8)
    for x in range(140):
        img[:, x, 0] = int(255 * x / 139.0)
        img[:, x, 2] = int(255 * (1.0 - x / 139.0))
    mesh = image_to_point_mesh(img, point_count=200, seed=42)
    smooth = rasterize_smooth_point_mesh(mesh, max_render_dim=140)

    assert smooth.shape == (90, 140, 3)
    assert smooth.dtype == np.uint8
    # Left should be blue-ish, right should be red-ish
    assert float(np.mean(smooth[:, :20, 2])) > float(np.mean(smooth[:, :20, 0]))
    assert float(np.mean(smooth[:, -20:, 0])) > float(np.mean(smooth[:, -20:, 2]))
