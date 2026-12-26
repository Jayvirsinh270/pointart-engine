"""Unit tests for Milestone 4 Binary STL export and 3D fabrication presets."""

from __future__ import annotations

from pathlib import Path

import pytest
from shapely.geometry import Point, Polygon

from engine.data import Shape
from engine.export import export_mesh_to_binary_stl, read_binary_stl_info
from engine.geometry import build_fabrication_3d, extrude_shape_to_mesh


def test_extrude_signed_volume_and_binary_stl_roundtrip(tmp_path: Path) -> None:
    """Extruded unit cube has exact positive signed volume and valid Binary STL bytes."""
    cube_shape = Shape(
        geometry=Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]),
        shape_id="cube",
    )
    mesh = extrude_shape_to_mesh(cube_shape, depth=5.0, z_offset=0.0)
    assert mesh.is_watertight_manifold()
    assert mesh.signed_volume() == pytest.approx(500.0, rel=1e-5)

    stl_path = tmp_path / "cube.stl"
    export_mesh_to_binary_stl(mesh, stl_path)
    info = read_binary_stl_info(stl_path)
    assert info.is_size_valid
    assert info.triangle_count == mesh.face_count
    assert info.size_mm[0] == pytest.approx(10.0, abs=1e-4)
    assert info.size_mm[1] == pytest.approx(10.0, abs=1e-4)
    assert info.size_mm[2] == pytest.approx(5.0, abs=1e-4)


@pytest.mark.parametrize("preset", ["flat_extrusion", "cookie_cutter", "keychain_sign"])
def test_build_fabrication_3d_all_presets_watertight(preset: str, tmp_path: Path) -> None:
    """All three 3D print presets produce watertight meshes seated at z=0 and valid STLs."""
    cut = Shape(
        geometry=Point(50.0, 50.0).buffer(30.0, quad_segs=16),
        shape_id="badge",
    )
    engrave = Shape(
        geometry=Point(50.0, 50.0).buffer(12.0, quad_segs=12),
        shape_id="emblem",
    )
    res = build_fabrication_3d(
        [cut],
        [engrave],
        preset=preset,
        target_width_mm=60.0,
    )
    assert res.all_watertight is True
    assert res.mesh.bounds[0][2] == pytest.approx(0.0, abs=1e-5)
    assert res.mesh.face_count > 20

    stl_path = tmp_path / f"{preset}.stl"
    export_mesh_to_binary_stl(res.mesh, stl_path)
    info = read_binary_stl_info(stl_path)
    assert info.is_size_valid
    assert info.size_mm[0] >= 59.0


def test_build_fabrication_3d_validation() -> None:
    """Invalid preset or empty shapes raise explicit ValueError."""
    sq = Shape(geometry=Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]))
    with pytest.raises(ValueError, match="Unsupported preset"):
        build_fabrication_3d([sq], preset="rocket_ship")
    with pytest.raises(ValueError, match="At least one"):
        build_fabrication_3d([], preset="flat_extrusion")
