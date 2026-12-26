"""Editable 2D vector export to SVG with layer and shape preservation."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import LinearRing, LineString, MultiPolygon, Polygon
from shapely.ops import unary_union

from engine.data.shape import Shape
from engine.geometry.bezier_fit import bezier_segments_to_svg_d, fit_cubic_bezier
from engine.geometry.centerline import CenterlineStroke
from engine.geometry.outlines import OutlineDocument
from engine.geometry.path_order import (
    optimize_score_stroke_order,
    order_cut_shapes_inside_out,
)
from engine.geometry.triangulation import PointMesh

SVG_NAMESPACE = "http://www.w3.org/2000/svg"

# Standard LightBurn color-to-operation mapping.
FABRICATION_LAYER_COLORS: dict[str, str] = {
    "CUT": "#000000",
    "SCORE": "#ff0000",
    "ENGRAVE": "#0000ff",
    "CALIBRATION": "#00aa00",
}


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
    fit_bezier: bool = True,
    bezier_tolerance: float = 1.0,
    corner_angle_deg: float = 50.0,
) -> Path:
    """Export an OutlineDocument of dot-connected paths into layered SVG.

    When ``fit_bezier=True`` (default), paths are fitted with corner-preserving
    cubic Bezier curves (``C`` commands) using Schneider's algorithm.
    """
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
        svg_pts = np.column_stack((pts[:, 0], (height - 1.0) - pts[:, 1]))
        if fit_bezier and len(svg_pts) >= 2:
            segments = fit_cubic_bezier(
                svg_pts,
                closed=outline.closed,
                tolerance=bezier_tolerance,
                corner_angle_deg=corner_angle_deg,
            )
            d_str = bezier_segments_to_svg_d(
                segments,
                closed=outline.closed,
                precision=precision,
            )
        else:
            parts = []
            for idx, (svg_x, svg_y) in enumerate(svg_pts):
                cmd = "M" if idx == 0 else "L"
                parts.append(f"{cmd} {float(svg_x):.{precision}f} {float(svg_y):.{precision}f}")
            if outline.closed:
                parts.append("Z")
            d_str = " ".join(parts)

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
                "d": d_str,
                "fill": fill_str,
                "fill-rule": "evenodd",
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


def _encode_ring_mm_d(
    coords: NDArray[np.float64],
    *,
    min_x: float,
    max_y: float,
    scale: float,
    padding_mm: float,
    precision: int,
    fit_bezier: bool,
    bezier_tolerance_mm: float,
    corner_angle_deg: float,
) -> str:
    ring = coords[:-1] if coords.shape[0] > 1 and np.allclose(coords[0], coords[-1]) else coords
    svg_pts = np.column_stack(
        (
            (ring[:, 0] - min_x) * scale + padding_mm,
            (max_y - ring[:, 1]) * scale + padding_mm,
        )
    )
    if fit_bezier and len(svg_pts) >= 2:
        if len(svg_pts) >= 4:
            # Remove sub-tolerance raster staircase jitter before corner detection & Bezier fit.
            simplified = LinearRing(svg_pts).simplify(
                tolerance=max(bezier_tolerance_mm, 0.1),
                preserve_topology=False,
            )
            simp_coords = np.asarray(simplified.coords[:-1], dtype=np.float64)
            if len(simp_coords) >= 3:
                svg_pts = simp_coords
        segments = fit_cubic_bezier(
            svg_pts,
            closed=True,
            tolerance=bezier_tolerance_mm,
            corner_angle_deg=corner_angle_deg,
        )
        return bezier_segments_to_svg_d(segments, closed=True, precision=precision)
    parts = [
        f"{'M' if idx == 0 else 'L'} {float(x):.{precision}f} {float(y):.{precision}f}"
        for idx, (x, y) in enumerate(svg_pts)
    ]
    parts.append("Z")
    return " ".join(parts)


def _normalize_fabrication_layers(
    shapes_or_layers: Sequence[Shape] | Mapping[str, Sequence[Shape]],
    default_layer: str,
) -> dict[str, list[Shape]]:
    if isinstance(shapes_or_layers, Mapping):
        layers: dict[str, list[Shape]] = {}
        for name, items in shapes_or_layers.items():
            key = str(name).strip().upper()
            if not key:
                raise ValueError("Layer names must be non-empty strings.")
            shape_list = list(items)
            for s in shape_list:
                if not isinstance(s, Shape):
                    raise TypeError(f"Expected Shape in layer '{name}', got {type(s).__name__}.")
            if shape_list:
                layers[key] = shape_list
        return layers

    shape_list = list(shapes_or_layers)
    for s in shape_list:
        if not isinstance(s, Shape):
            raise TypeError(f"Expected Shape instances, got {type(s).__name__}.")
    return {default_layer.upper(): shape_list} if shape_list else {}


def _encode_stroke_mm_d(
    coords: NDArray[np.float64],
    *,
    closed: bool,
    min_x: float,
    max_y: float,
    scale: float,
    padding_mm: float,
    precision: int,
    fit_bezier: bool,
    bezier_tolerance_mm: float,
    corner_angle_deg: float,
) -> str:
    svg_pts = np.column_stack(
        (
            (coords[:, 0] - min_x) * scale + padding_mm,
            (max_y - coords[:, 1]) * scale + padding_mm,
        )
    )
    if fit_bezier and len(svg_pts) >= 2:
        if len(svg_pts) >= 4:
            simplified = (
                LinearRing(svg_pts) if closed else LineString(svg_pts)
            ).simplify(
                tolerance=max(bezier_tolerance_mm * 0.6, 0.08),
                preserve_topology=False,
            )
            simp_coords = np.asarray(
                simplified.coords[:-1] if closed else simplified.coords,
                dtype=np.float64,
            )
            if len(simp_coords) >= (3 if closed else 2):
                svg_pts = simp_coords
        segments = fit_cubic_bezier(
            svg_pts,
            closed=closed,
            tolerance=bezier_tolerance_mm,
            corner_angle_deg=corner_angle_deg,
        )
        return bezier_segments_to_svg_d(segments, closed=closed, precision=precision)
    parts = [
        f"{'M' if idx == 0 else 'L'} {float(x):.{precision}f} {float(y):.{precision}f}"
        for idx, (x, y) in enumerate(svg_pts)
    ]
    if closed:
        parts.append("Z")
    return " ".join(parts)


def _offset_cut_shapes_mm(
    cut_shapes: Sequence[Shape],
    *,
    margin_raw_units: float,
) -> list[Shape]:
    """Expand CUT shapes outward by ``margin_raw_units`` (rounded join), merging overlaps."""
    buffered = [
        poly.buffer(margin_raw_units, join_style=1, quad_segs=16)
        for shape in cut_shapes
        for poly in shape.polygons()
    ]
    if not buffered:
        return list(cut_shapes)
    merged = unary_union(buffered)
    polys: list[Polygon] = []
    if isinstance(merged, Polygon):
        polys = [merged]
    elif isinstance(merged, MultiPolygon):
        polys = list(merged.geoms)
    return [
        Shape(geometry=p, shape_id=f"cut_margin_{idx}", shape_type="cut_outline")
        for idx, p in enumerate(polys)
        if not p.is_empty and p.area > 0.0
    ]


def export_fabrication_svg(
    shapes_or_layers: Sequence[Shape] | Mapping[str, Sequence[Shape]],
    output_path: str | Path,
    *,
    target_width_mm: float = 100.0,
    padding_mm: float = 2.0,
    cut_margin_mm: float = 0.0,
    score_strokes: Sequence[CenterlineStroke] | None = None,
    precision: int = 3,
    default_layer: str = "CUT",
    stroke_width_mm: float = 0.1,
    fit_bezier: bool = True,
    optimize_order: bool = True,
    bezier_tolerance_mm: float = 0.15,
    corner_angle_deg: float = 50.0,
    calibration_square_mm: float | None = None,
) -> Path:
    """Export Shapes and optional single-line SCORE strokes as a millimeter SVG.

    Writes explicit ``width="...mm"`` and ``height="...mm"`` paired with a matching
    ``viewBox``, LightBurn-compatible layer colors (``CUT`` = ``#000000``,
    ``SCORE`` = ``#ff0000``, ``ENGRAVE`` = ``#0000ff``), ``fill-rule="evenodd"`` for
    arbitrary nested holes, optional outward sticker/keychain ``cut_margin_mm``, and
    corner-preserving cubic Bezier fitting.
    """
    if (
        isinstance(target_width_mm, bool)
        or not isinstance(target_width_mm, (int, float))
        or not math.isfinite(target_width_mm)
        or target_width_mm <= 0.0
    ):
        raise ValueError(f"target_width_mm must be > 0, got {target_width_mm!r}.")
    if (
        isinstance(padding_mm, bool)
        or not isinstance(padding_mm, (int, float))
        or not math.isfinite(padding_mm)
        or padding_mm < 0.0
    ):
        raise ValueError(f"padding_mm must be >= 0, got {padding_mm!r}.")
    if (
        isinstance(cut_margin_mm, bool)
        or not isinstance(cut_margin_mm, (int, float))
        or not math.isfinite(cut_margin_mm)
        or cut_margin_mm < 0.0
    ):
        raise ValueError(f"cut_margin_mm must be >= 0, got {cut_margin_mm!r}.")
    if isinstance(precision, bool) or not isinstance(precision, int) or precision < 0:
        raise ValueError(f"precision must be a non-negative integer, got {precision!r}.")
    if calibration_square_mm is not None and (
        isinstance(calibration_square_mm, bool)
        or not isinstance(calibration_square_mm, (int, float))
        or not math.isfinite(calibration_square_mm)
        or calibration_square_mm <= 0.0
    ):
        raise ValueError(
            f"calibration_square_mm must be > 0 or None, got {calibration_square_mm!r}."
        )

    layers = _normalize_fabrication_layers(shapes_or_layers, default_layer=default_layer)
    strokes = list(score_strokes) if score_strokes else []
    all_shapes = [shape for group in layers.values() for shape in group]
    if not all_shapes and not strokes:
        raise ValueError(
            "Cannot export fabrication SVG: at least one Shape or SCORE stroke is required."
        )

    bounds_list = [shape.bounds for shape in all_shapes]
    for st in strokes:
        pts = st.points
        bounds_list.append(
            (float(np.min(pts[:, 0])), float(np.min(pts[:, 1])), float(np.max(pts[:, 0])), float(np.max(pts[:, 1])))
        )
    art_min_x = min(b[0] for b in bounds_list)
    art_min_y = min(b[1] for b in bounds_list)
    art_max_x = max(b[2] for b in bounds_list)
    art_max_y = max(b[3] for b in bounds_list)

    # Scale is computed from the ORIGINAL artwork width so cut_margin_mm adds physical bleed
    # outward around the sticker/keychain without shrinking the artwork.
    raw_w = max(art_max_x - art_min_x, 1e-9)
    scale = float(target_width_mm) / raw_w

    if cut_margin_mm > 0.0 and "CUT" in layers:
        margin_raw = float(cut_margin_mm) / scale
        layers["CUT"] = _offset_cut_shapes_mm(layers["CUT"], margin_raw_units=margin_raw)
        all_shapes = [shape for group in layers.values() for shape in group]
        bounds_list = [shape.bounds for shape in all_shapes]
        for st in strokes:
            pts = st.points
            bounds_list.append(
                (float(np.min(pts[:, 0])), float(np.min(pts[:, 1])), float(np.max(pts[:, 0])), float(np.max(pts[:, 1])))
            )

    if optimize_order:
        if "CUT" in layers:
            layers["CUT"] = order_cut_shapes_inside_out(layers["CUT"])
        if strokes:
            strokes = optimize_score_stroke_order(strokes).strokes

    min_x = min(b[0] for b in bounds_list)
    min_y = min(b[1] for b in bounds_list)
    max_x = max(b[2] for b in bounds_list)
    max_y = max(b[3] for b in bounds_list)

    art_w_mm = max((max_x - min_x) * scale, 1e-6)
    art_h_mm = max((max_y - min_y) * scale, 1e-6)
    pad = float(padding_mm)

    width_mm = art_w_mm + 2.0 * pad
    height_mm = art_h_mm + 2.0 * pad
    if calibration_square_mm is not None:
        cal_size = float(calibration_square_mm)
        width_mm = max(width_mm, cal_size + 2.0 * pad)
        height_mm += cal_size + max(pad, 2.0)

    ET.register_namespace("", SVG_NAMESPACE)
    svg_root = ET.Element(
        f"{{{SVG_NAMESPACE}}}svg",
        attrib={
            "version": "1.1",
            "viewBox": f"0 0 {width_mm:.{precision}f} {height_mm:.{precision}f}",
            "width": f"{width_mm:.{precision}f}mm",
            "height": f"{height_mm:.{precision}f}mm",
        },
    )

    for layer_name, layer_shapes in layers.items():
        color = FABRICATION_LAYER_COLORS.get(layer_name, FABRICATION_LAYER_COLORS["CUT"])
        is_engrave = layer_name == "ENGRAVE"
        group_el = ET.SubElement(
            svg_root,
            f"{{{SVG_NAMESPACE}}}g",
            attrib={"id": layer_name},
        )
        for idx, shape in enumerate(layer_shapes):
            base_id = shape.shape_id.strip() or f"{layer_name.lower()}_{idx}"
            circle_meta = shape.metadata.get("circle")
            if isinstance(circle_meta, (list, tuple)) and len(circle_meta) == 3:
                cx = (float(circle_meta[0]) - min_x) * scale + pad
                cy = (max_y - float(circle_meta[1])) * scale + pad
                rad = float(circle_meta[2]) * scale
                ET.SubElement(
                    group_el,
                    f"{{{SVG_NAMESPACE}}}circle",
                    attrib={
                        "id": base_id,
                        "cx": f"{cx:.{precision}f}",
                        "cy": f"{cy:.{precision}f}",
                        "r": f"{rad:.{precision}f}",
                        "fill": color if is_engrave else "none",
                        "stroke": "none" if is_engrave else color,
                    },
                )
                continue
            polys = shape.polygons()
            for poly_idx, poly in enumerate(polys):
                subpaths = [
                    _encode_ring_mm_d(
                        np.asarray(poly.exterior.coords, dtype=np.float64),
                        min_x=min_x,
                        max_y=max_y,
                        scale=scale,
                        padding_mm=pad,
                        precision=precision,
                        fit_bezier=fit_bezier,
                        bezier_tolerance_mm=bezier_tolerance_mm,
                        corner_angle_deg=corner_angle_deg,
                    )
                ]
                for interior in poly.interiors:
                    subpaths.append(
                        _encode_ring_mm_d(
                            np.asarray(interior.coords, dtype=np.float64),
                            min_x=min_x,
                            max_y=max_y,
                            scale=scale,
                            padding_mm=pad,
                            precision=precision,
                            fit_bezier=fit_bezier,
                            bezier_tolerance_mm=bezier_tolerance_mm,
                            corner_angle_deg=corner_angle_deg,
                        )
                    )
                path_id = base_id if len(polys) == 1 else f"{base_id}_{poly_idx}"
                ET.SubElement(
                    group_el,
                    f"{{{SVG_NAMESPACE}}}path",
                    attrib={
                        "id": path_id,
                        "d": " ".join(subpaths),
                        "fill": color if is_engrave else "none",
                        "fill-rule": "evenodd",
                        "stroke": color,
                        "stroke-width": f"{stroke_width_mm:.{precision}f}",
                        "stroke-linejoin": "round",
                    },
                )

    if strokes:
        score_color = FABRICATION_LAYER_COLORS["SCORE"]
        score_group = ET.SubElement(
            svg_root,
            f"{{{SVG_NAMESPACE}}}g",
            attrib={"id": "SCORE"},
        )
        for st in strokes:
            d_str = _encode_stroke_mm_d(
                st.points,
                closed=st.closed,
                min_x=min_x,
                max_y=max_y,
                scale=scale,
                padding_mm=pad,
                precision=precision,
                fit_bezier=fit_bezier,
                bezier_tolerance_mm=bezier_tolerance_mm,
                corner_angle_deg=corner_angle_deg,
            )
            if not d_str:
                continue
            ET.SubElement(
                score_group,
                f"{{{SVG_NAMESPACE}}}path",
                attrib={
                    "id": st.stroke_id,
                    "d": d_str,
                    "fill": "none",
                    "stroke": score_color,
                    "stroke-width": f"{stroke_width_mm:.{precision}f}",
                    "stroke-linecap": "round",
                    "stroke-linejoin": "round",
                },
            )

    if calibration_square_mm is not None:
        cal_size = float(calibration_square_mm)
        cal_y = art_h_mm + pad + max(pad, 2.0)
        cal_group = ET.SubElement(
            svg_root,
            f"{{{SVG_NAMESPACE}}}g",
            attrib={"id": "CALIBRATION"},
        )
        ET.SubElement(
            cal_group,
            f"{{{SVG_NAMESPACE}}}rect",
            attrib={
                "id": f"cal_square_{cal_size:g}mm",
                "x": f"{pad:.{precision}f}",
                "y": f"{cal_y:.{precision}f}",
                "width": f"{cal_size:.{precision}f}",
                "height": f"{cal_size:.{precision}f}",
                "fill": "none",
                "stroke": FABRICATION_LAYER_COLORS["CALIBRATION"],
                "stroke-width": f"{stroke_width_mm:.{precision}f}",
            },
        )

    tree = ET.ElementTree(svg_root)
    ET.indent(tree, space="  ")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return target
