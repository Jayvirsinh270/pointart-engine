"""Pure-NumPy Binary STL exporter and verifier (zero extra dependencies)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engine.geometry.extrusion_3d import TriangleMesh

_HEADER_SIZE = 80
_RECORD_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ]
)


@dataclass(frozen=True)
class BinarySTLInfo:
    """Summary read directly back from a Binary STL file for verification."""

    header_text: str
    triangle_count: int
    file_size_bytes: int
    expected_size_bytes: int
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]

    @property
    def is_size_valid(self) -> bool:
        return self.file_size_bytes == self.expected_size_bytes

    @property
    def size_mm(self) -> tuple[float, float, float]:
        return (
            self.max_xyz[0] - self.min_xyz[0],
            self.max_xyz[1] - self.min_xyz[1],
            self.max_xyz[2] - self.min_xyz[2],
        )


def export_mesh_to_binary_stl(
    mesh: TriangleMesh,
    output_path: str | Path,
    *,
    header_text: str = "PointArt Engine Binary STL (units: mm)",
) -> Path:
    """Write a ``TriangleMesh`` as a standard little-endian Binary STL file.

    Compatible with PrusaSlicer, OrcaSlicer, Bambu Studio, Cura, Blender, and Fusion.
    """
    if not isinstance(mesh, TriangleMesh):
        raise TypeError(f"Expected a TriangleMesh instance, got {type(mesh).__name__}.")
    if mesh.face_count == 0:
        raise ValueError("Cannot export empty TriangleMesh to STL.")

    verts = mesh.vertices.astype(np.float32)
    faces = mesh.faces
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    raw_normals = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(raw_normals, axis=1, keepdims=True)
    safe_lengths = np.where(lengths > 1e-12, lengths, 1.0)
    normals = np.where(lengths > 1e-12, raw_normals / safe_lengths, 0.0).astype(np.float32)

    records = np.empty(mesh.face_count, dtype=_RECORD_DTYPE)
    records["normal"] = normals
    records["v0"] = v0
    records["v1"] = v1
    records["v2"] = v2
    records["attr"] = 0

    header_bytes = header_text.encode("ascii", errors="replace")[:_HEADER_SIZE].ljust(
        _HEADER_SIZE, b" "
    )

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        handle.write(header_bytes)
        handle.write(struct.pack("<I", mesh.face_count))
        handle.write(records.tobytes())
    return target


def read_binary_stl_info(stl_path: str | Path) -> BinarySTLInfo:
    """Read header, triangle count, file-size integrity, and bounds from a Binary STL."""
    target = Path(stl_path)
    raw = target.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"Invalid Binary STL: file too short ({len(raw)} bytes).")
    header = raw[:_HEADER_SIZE].decode("ascii", errors="replace").strip()
    tri_count = struct.unpack("<I", raw[80:84])[0]
    expected_size = 84 + 50 * tri_count

    if tri_count == 0 or len(raw) < expected_size:
        return BinarySTLInfo(
            header_text=header,
            triangle_count=tri_count,
            file_size_bytes=len(raw),
            expected_size_bytes=expected_size,
            min_xyz=(0.0, 0.0, 0.0),
            max_xyz=(0.0, 0.0, 0.0),
        )

    records = np.frombuffer(raw, dtype=_RECORD_DTYPE, count=tri_count, offset=84)
    all_verts = np.vstack((records["v0"], records["v1"], records["v2"]))
    mins = np.min(all_verts, axis=0)
    maxs = np.max(all_verts, axis=0)
    return BinarySTLInfo(
        header_text=header,
        triangle_count=tri_count,
        file_size_bytes=len(raw),
        expected_size_bytes=expected_size,
        min_xyz=(float(mins[0]), float(mins[1]), float(mins[2])),
        max_xyz=(float(maxs[0]), float(maxs[1]), float(maxs[2])),
    )
