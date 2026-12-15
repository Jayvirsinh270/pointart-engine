"""Unit tests for Phase 10 2D-to-3D polygon extrusion and mesh validation."""

from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from engine.data import Shape
from engine.geometry import TriangleMesh, extrude_shape_to_mesh


def test_extrude_unit_square_is_watertight_manifold() -> None:
    """Extruding a closed square produces a watertight manifold mesh with exact Z bounds."""
    square = Shape(
        geometry=Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]),
        shape_id="unit_square",
    )
    mesh = extrude_shape_to_mesh(square, depth=2.5, z_offset=1.0)

    assert isinstance(mesh, TriangleMesh)
    assert mesh.vertex_count == 8
    assert mesh.face_count == 12
    assert mesh.is_watertight_manifold()
    assert np.min(mesh.vertices[:, 2]) == pytest.approx(1.0)
    assert np.max(mesh.vertices[:, 2]) == pytest.approx(3.5)


def test_extrude_concave_and_holed_polygons_are_watertight() -> None:
    """Concave polygons (L-shape) and polygons with holes extrude into watertight meshes."""
    l_shape = Shape(
        geometry=Polygon(
            [(0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0)]
        ),
        shape_id="l_shape",
    )
    l_mesh = extrude_shape_to_mesh(l_shape, depth=1.0)
    assert l_mesh.is_watertight_manifold()

    frame = Shape(
        geometry=Polygon(
            shell=[(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)],
            holes=[[(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]],
        ),
        shape_id="frame",
    )
    frame_mesh = extrude_shape_to_mesh(frame, depth=0.5)
    assert frame_mesh.is_watertight_manifold()


def test_mesh_save_obj_and_validation(tmp_path: Path) -> None:
    """save_obj writes valid Wavefront OBJ vertices/faces; invalid inputs raise errors."""
    tri = Shape(
        geometry=Polygon([(0.0, 0.0), (2.0, 0.0), (1.0, 2.0)]),
        shape_id="tri",
    )
    mesh = extrude_shape_to_mesh(tri, depth=1.0)
    obj_path = tmp_path / "tri.obj"
    mesh.save_obj(obj_path)

    content = obj_path.read_text(encoding="utf-8")
    v_lines = [line for line in content.splitlines() if line.startswith("v ")]
    f_lines = [line for line in content.splitlines() if line.startswith("f ")]
    assert len(v_lines) == mesh.vertex_count
    assert len(f_lines) == mesh.face_count

    with pytest.raises(ValueError, match="depth"):
        extrude_shape_to_mesh(tri, depth=0.0)

    with pytest.raises(ValueError, match="out-of-range"):
        TriangleMesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 9]])
