"""Editable 2D vector export to SVG with layer and shape preservation."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import Polygon

from engine.data.shape import Shape
from engine.geometry.outlines import OutlineDocument
from engine.geometry.triangulation import PointMesh

SVG_NAMESPACE = "http://www.w3.org/2000/svg"


def _normalize_layers(
    shapes_or_layers: Sequence[Shape] | Mapping[str, Sequence[Shape]],
) -> dict[str, list[Shape]]:
    """Normalize either a sequence of Shapes or a layer mapping into {layer: [Shape, ...]}."""
    if isinstance(shapes_or_layers, Mapping):
        normalized: dict[str, list[Shape]] = {}
        for layer_name, layer_shapes in shapes_or_layers.items():
            if not isinstance(layer_name, str) or not layer_name.strip():
                raise ValueError("Layer names must be non-empty strings.")
            shape_list = list(layer_shapes)
            for shape in shape_list:
                if not isinstance(shape, Shape):
                    raise TypeError(
                        f"Expected Shape instances in layer '{layer_name}', "
                        f"got {type(shape).__name__}."
                    )
            normalized[layer_name] = shape_list
        return normalized

    shape_list = list(shapes_or_layers)
    grouped: dict[str, list[Shape]] = {}
    for shape in shape_list:
        if not isinstance(shape, Shape):
            raise TypeError(f"Expected Shape instances, got {type(shape).__name__}.")
        layer = str(shape.metadata.get("layer", "layer_0"))
        grouped.setdefault(layer, []).append(shape)
    return grouped


def _ring_to_svg_subpath(
    coords: NDArray[np.float64],
    *,
    min_x: float,
    max_y: float,
    padding: float,
    precision: int,
) -> str:
    """Convert a closed coordinate ring from Cartesian Y-up to an SVG path subpath."""
    ring = coords[:-1] if coords.shape[0] > 1 and np.allclose(coords[0], coords[-1]) else coords
    parts: list[str] = []
    for idx, (x, y) in enumerate(ring):
        svg_x = x - min_x + padding
        svg_y = max_y - y + padding
        cmd = "M" if idx == 0 else "L"
        parts.append(f"{cmd} {svg_x:.{precision}f} {svg_y:.{precision}f}")
    parts.append("Z")
    return " ".join(parts)


def _polygon_to_svg_d(
    polygon: Polygon,
    *,
    min_x: float,
    max_y: float,
    padding: float,
    precision: int,
) -> str:
    """Encode a Shapely Polygon (exterior + interior holes) as an SVG path `d` string."""
    subpaths = [
        _ring_to_svg_subpath(
            np.asarray(polygon.exterior.coords, dtype=np.float64),
            min_x=min_x,
            max_y=max_y,
            padding=padding,
            precision=precision,
        )
    ]
    for interior in polygon.interiors:
        subpaths.append(
            _ring_to_svg_subpath(
                np.asarray(interior.coords, dtype=np.float64),
                min_x=min_x,
                max_y=max_y,
                padding=padding,
                precision=precision,
            )
        )
    return " ".join(subpaths)


def export_shapes_to_svg(
    shapes_or_layers: Sequence[Shape] | Mapping[str, Sequence[Shape]],
    output_path: str | Path,
    *,
    viewbox_padding: float = 0.5,
    precision: int = 3,
    default_fill: str = "none",
    default_stroke: str = "#1f77b4",
    default_stroke_width: float = 1.5,
) -> Path:
    """Export one or more Shapes (or named layers of Shapes) to an editable SVG file.

    Converts ``cartesian_2d`` (+Y upward) coordinates into SVG (+Y downward)
    within a positive ``viewBox="0 0 width height"``.

    Args:
        shapes_or_layers: Sequence of ``Shape`` objects or mapping of ``{layer_name: shapes}``.
        output_path: Destination ``.svg`` file path.
        viewbox_padding: Margin added around the geometry bounds (>= 0).
        precision: Decimal places for SVG path coordinates (>= 0).
        default_fill: Fallback SVG ``fill`` attribute when not set in ``shape.style``.
        default_stroke: Fallback SVG ``stroke`` attribute when not set in ``shape.style``.
        default_stroke_width: Fallback SVG ``stroke-width`` when not set in ``shape.style``.

    Returns:
        The written SVG file ``Path``.
    """
    if (
        isinstance(viewbox_padding, bool)
        or not isinstance(viewbox_padding, (int, float))
        or not math.isfinite(viewbox_padding)
        or viewbox_padding < 0
    ):
        raise ValueError(
            f"viewbox_padding must be a non-negative finite number, got {viewbox_padding!r}."
        )
    if isinstance(precision, bool) or not isinstance(precision, int) or precision < 0:
        raise ValueError(f"precision must be a non-negative integer, got {precision!r}.")

    layers = _normalize_layers(shapes_or_layers)
    all_shapes = [shape for group in layers.values() for shape in group]
    if not all_shapes:
        raise ValueError("Cannot export SVG: at least one Shape is required.")

    bounds_list = [shape.bounds for shape in all_shapes]
    min_x = min(b[0] for b in bounds_list)
    min_y = min(b[1] for b in bounds_list)
    max_x = max(b[2] for b in bounds_list)
    max_y = max(b[3] for b in bounds_list)

    pad = float(viewbox_padding)
    width = max((max_x - min_x) + 2.0 * pad, 1.0)
    height = max((max_y - min_y) + 2.0 * pad, 1.0)

    ET.register_namespace("", SVG_NAMESPACE)
    svg_root = ET.Element(
        f"{{{SVG_NAMESPACE}}}svg",
        attrib={
            "version": "1.1",
            "viewBox": f"0 0 {width:.{precision}f} {height:.{precision}f}",
            "width": f"{width:.{precision}f}",
            "height": f"{height:.{precision}f}",
        },
    )

    for layer_name, layer_shapes in layers.items():
        group_el = ET.SubElement(
            svg_root,
            f"{{{SVG_NAMESPACE}}}g",
            attrib={"id": layer_name},
        )
        for idx, shape in enumerate(layer_shapes):
            base_id = shape.shape_id.strip() or f"{layer_name}_shape_{idx}"
            fill = str(shape.style.get("fill", default_fill))
            stroke = str(shape.style.get("stroke", default_stroke))
            stroke_width = str(shape.style.get("stroke_width", default_stroke_width))
            fill_opacity = shape.style.get("fill_opacity")

            polys = shape.polygons()
            for poly_idx, poly in enumerate(polys):
                path_id = base_id if len(polys) == 1 else f"{base_id}_{poly_idx}"
                d_str = _polygon_to_svg_d(
                    poly,
                    min_x=min_x,
                    max_y=max_y,
                    padding=pad,
                    precision=precision,
                )
                attrib: dict[str, str] = {
                    "id": path_id,
                    "d": d_str,
                    "fill": fill,
                    "fill-rule": "evenodd",
                    "stroke": stroke,
                    "stroke-width": stroke_width,
                }
                if fill_opacity is not None:
                    attrib["fill-opacity"] = str(fill_opacity)
                ET.SubElement(group_el, f"{{{SVG_NAMESPACE}}}path", attrib=attrib)

    tree = ET.ElementTree(svg_root)
    ET.indent(tree, space="  ")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return target


def export_point_mesh_to_svg(
    mesh: PointMesh,
    output_path: str | Path,
    *,
    precision: int = 2,
    seam_stroke_width: float = 0.6,
) -> Path:
    """Export a colored Delaunay PointMesh to an editable SVG of triangle polygons.

    Args:
        mesh: Source ``PointMesh``.
        output_path: Destination ``.svg`` file path.
        precision: Coordinate decimal places.
        seam_stroke_width: Thin matching-color stroke to prevent anti-aliasing gaps.

    Returns:
        The written SVG file ``Path``.
    """
    if not isinstance(mesh, PointMesh):
        raise TypeError(f"Expected a PointMesh instance, got {type(mesh).__name__}.")
    if mesh.triangle_count == 0:
        raise ValueError("Cannot export PointMesh SVG: mesh has 0 triangles.")

    width, height = mesh.image_size
    ET.register_namespace("", SVG_NAMESPACE)
    svg_root = ET.Element(
        f"{{{SVG_NAMESPACE}}}svg",
        attrib={
            "version": "1.1",
            "viewBox": f"0 0 {width} {height}",
            "width": str(width),
            "height": str(height),
        },
    )

    mesh_group = ET.SubElement(
        svg_root,
        f"{{{SVG_NAMESPACE}}}g",
        attrib={"id": "point_mesh_triangles"},
    )
    pts = mesh.point_set.points
    for tri_idx, (i0, i1, i2) in enumerate(mesh.triangles):
        r, g, b = (int(c) for c in mesh.face_colors[tri_idx])
        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        coords_str = " ".join(
            f"{float(pts[idx, 0]):.{precision}f},{float((height - 1.0) - pts[idx, 1]):.{precision}f}"
            for idx in (int(i0), int(i1), int(i2))
        )
        ET.SubElement(
            mesh_group,
            f"{{{SVG_NAMESPACE}}}polygon",
            attrib={
                "id": f"tri_{tri_idx}",
                "points": coords_str,
                "fill": hex_color,
                "stroke": hex_color,
                "stroke-width": f"{seam_stroke_width:.2f}",
                "stroke-linejoin": "round",
            },
        )

    tree = ET.ElementTree(svg_root)
    ET.indent(tree, space="  ")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return target


def export_outlines_to_svg(
    document: OutlineDocument,
    output_path: str | Path,
    *,
    precision: int = 2,
    stroke_width: float = 1.6,
) -> Path:
    """Export an OutlineDocument of dot-connected paths into layered SVG."""
    if not isinstance(document, OutlineDocument):
        raise TypeError(
            f"Expected an OutlineDocument instance, got {type(document).__name__}."
        )
    if not document.paths:
        raise ValueError("Cannot export OutlineDocument SVG: no outline paths exist.")

    width, height = document.image_size
    ET.register_namespace("", SVG_NAMESPACE)
    svg_root = ET.Element(
        f"{{{SVG_NAMESPACE}}}svg",
        attrib={
            "version": "1.1",
            "viewBox": f"0 0 {width} {height}",
            "width": str(width),
            "height": str(height),
        },
    )

    layer_groups: dict[str, ET.Element] = {}
    for outline in document.paths:
        group = layer_groups.get(outline.layer)
        if group is None:
            group = ET.SubElement(
                svg_root,
                f"{{{SVG_NAMESPACE}}}g",
                attrib={"id": outline.layer},
            )
            layer_groups[outline.layer] = group

        pts = outline.point_set.points
        parts = []
        for idx, (x, y) in enumerate(pts):
            cmd = "M" if idx == 0 else "L"
            svg_x = float(x)
            svg_y = float((height - 1.0) - y)
            parts.append(f"{cmd} {svg_x:.{precision}f} {svg_y:.{precision}f}")
        if outline.closed:
            parts.append("Z")

        sr, sg, sb = outline.stroke_color
        if outline.fill_color is not None and outline.closed:
            fr, fg, fb = outline.fill_color
            fill_str = f"#{fr:02x}{fg:02x}{fb:02x}"
        else:
            fill_str = "none"

        ET.SubElement(
            group,
            f"{{{SVG_NAMESPACE}}}path",
            attrib={
                "id": outline.path_id,
                "d": " ".join(parts),
                "fill": fill_str,
                "stroke": f"#{sr:02x}{sg:02x}{sb:02x}",
                "stroke-width": f"{stroke_width:.2f}",
                "stroke-linejoin": "round",
                "stroke-linecap": "round",
            },
        )

    tree = ET.ElementTree(svg_root)
    ET.indent(tree, space="  ")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return target
