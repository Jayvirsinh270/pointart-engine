"""Builders for separate visual layers (points, edges, clusters, boundaries) in QGraphicsScene."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItemGroup,
    QGraphicsLineItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsScene,
)

from engine.geometry.outlines import OutlineDocument, OutlinePath, catmull_rom_to_bezier
from engine.pipeline.processor import PipelineResult
from engine.spatial.clustering import NOISE_LABEL

CLUSTER_PALETTE: tuple[str, ...] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#bcbd22",
)


@dataclass
class CanvasLayers:
    """References to toggleable QGraphicsItemGroup layers and editable items."""

    points_group: QGraphicsItemGroup
    edges_group: QGraphicsItemGroup
    clusters_group: QGraphicsItemGroup
    boundaries_group: QGraphicsItemGroup
    mesh_group: QGraphicsItemGroup | None = None
    point_items: list[QGraphicsEllipseItem] = field(default_factory=list)
    triangle_items: list[QGraphicsPolygonItem] = field(default_factory=list)
    vert_to_triangles: dict[int, list[int]] = field(default_factory=dict)
    outline_items: list[QGraphicsPathItem] = field(default_factory=list)
    outline_offsets: list[tuple[int, int]] = field(default_factory=list)
    point_radius: float = 0.03

    def set_visibility(
        self,
        *,
        show_points: bool,
        show_edges: bool,
        show_clusters: bool,
        show_boundaries: bool,
        show_mesh: bool = True,
    ) -> None:
        """Toggle visibility of each intermediate visual layer independently."""
        self.points_group.setVisible(show_points)
        self.edges_group.setVisible(show_edges)
        self.clusters_group.setVisible(show_clusters)
        self.boundaries_group.setVisible(show_boundaries)
        if self.mesh_group is not None:
            self.mesh_group.setVisible(show_mesh)

    def update_mesh_vertex(
        self,
        vertex_idx: int,
        new_x: float,
        new_y: float,
        points: np.ndarray,
        triangles: np.ndarray,
    ) -> None:
        """Update the moved dot and its connected triangle polygons in O(degree) time."""
        self.update_mesh_vertices(np.array([vertex_idx], dtype=np.int64), points, triangles)

    def update_mesh_vertices(
        self,
        vertex_indices: np.ndarray,
        points: np.ndarray,
        triangles: np.ndarray,
    ) -> None:
        """Batch-update moved dots and all connected triangle polygons without duplicates."""
        r = self.point_radius
        touched_triangles: set[int] = set()
        for raw_idx in vertex_indices:
            idx = int(raw_idx)
            if 0 <= idx < len(self.point_items):
                px = float(points[idx, 0])
                py = -float(points[idx, 1])
                self.point_items[idx].setRect(px - r, py - r, r * 2.0, r * 2.0)
            touched_triangles.update(self.vert_to_triangles.get(idx, ()))

        for tri_idx in touched_triangles:
            i0, i1, i2 = (int(v) for v in triangles[tri_idx])
            qpoly = QPolygonF(
                [
                    QPointF(float(points[i0, 0]), -float(points[i0, 1])),
                    QPointF(float(points[i1, 0]), -float(points[i1, 1])),
                    QPointF(float(points[i2, 0]), -float(points[i2, 1])),
                ]
            )
            self.triangle_items[tri_idx].setPolygon(qpoly)

    def update_outline_paths(
        self,
        affected_indices: list[int],
        outline_doc: OutlineDocument,
    ) -> None:
        """Batch-update moved outline dots and their QPainterPath curves."""
        r = self.point_radius
        for p_idx in affected_indices:
            if not (0 <= p_idx < len(outline_doc.paths)):
                continue
            outline = outline_doc.paths[p_idx]
            pts = outline.point_set.points
            start_offset, _ = self.outline_offsets[p_idx]
            for local_i, (x, y) in enumerate(pts):
                item_idx = start_offset + local_i
                if 0 <= item_idx < len(self.point_items):
                    self.point_items[item_idx].setRect(
                        float(x) - r,
                        -float(y) - r,
                        r * 2.0,
                        r * 2.0,
                    )
            if 0 <= p_idx < len(self.outline_items):
                self.outline_items[p_idx].setPath(_outline_to_qpainter_path(outline))


def _outline_to_qpainter_path(outline: OutlinePath) -> QPainterPath:
    """Convert an OutlinePath (cartesian_2d +Y up) into a smooth cubic Bezier QPainterPath."""
    path = QPainterPath()
    pts = outline.point_set.points
    if len(pts) == 0:
        return path
    path.moveTo(float(pts[0, 0]), -float(pts[0, 1]))
    if len(pts) >= 3:
        for (c1x, c1y), (c2x, c2y), (ex, ey) in catmull_rom_to_bezier(
            pts,
            closed=outline.closed,
        ):
            path.cubicTo(c1x, -c1y, c2x, -c2y, ex, -ey)
    else:
        for x, y in pts[1:]:
            path.lineTo(float(x), -float(y))
    if outline.closed:
        path.closeSubpath()
    return path


def _compute_point_radius(result: PipelineResult) -> float:
    """Choose a fine, crisp dot radius scaled to the point-set bounds."""
    bounds = result.point_set.bounds
    if bounds is None:
        return 0.025
    width = max(bounds[2] - bounds[0], 1e-6)
    height = max(bounds[3] - bounds[1], 1e-6)
    diag = float(np.hypot(width, height))
    return max(diag * 0.0014, 0.014)


def build_canvas_layers(
    scene: QGraphicsScene,
    result: PipelineResult,
    *,
    preview_mode: str = "cutout",
) -> CanvasLayers:
    """Populate ``scene`` with separate layers for points, edges, clusters, and boundaries.

    Converts ``cartesian_2d`` (+Y upward) coordinates into QGraphicsScene (+Y downward)
    by negating the Y coordinate. ``preview_mode`` controls cutout rendering:
    ``"cutout"`` (checkerboard RGBA subject) or ``"laser"`` (white sheet + engrave + cut).
    """
    scene.clear()

    mesh_group = QGraphicsItemGroup()
    mesh_group.setZValue(0.5)
    edges_group = QGraphicsItemGroup()
    edges_group.setZValue(1.0)
    points_group = QGraphicsItemGroup()
    points_group.setZValue(2.0)
    clusters_group = QGraphicsItemGroup()
    clusters_group.setZValue(3.0)
    boundaries_group = QGraphicsItemGroup()
    boundaries_group.setZValue(4.0)

    pts = result.point_set.points
    radius = _compute_point_radius(result)

    # 0. Colored PointMesh / Smooth Gouraud Shading / Photo Cutout / Laser Preview layer
    triangle_items: list[QGraphicsPolygonItem] = []
    vert_to_triangles: dict[int, list[int]] = {}
    if preview_mode == "laser" and result.laser_preview_image is not None:
        rgb = np.ascontiguousarray(result.laser_preview_image)
        h_out, w_out = rgb.shape[:2]
        qimg = QImage(
            rgb.data,
            w_out,
            h_out,
            w_out * 3,
            QImage.Format.Format_RGB888,
        ).copy()
        pix_item = QGraphicsPixmapItem(QPixmap.fromImage(qimg))
        pix_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        pix_item.setPos(0.0, -float(h_out - 1))
        mesh_group.addToGroup(pix_item)
    elif result.cutout_preview_image is not None:
        rgba = np.ascontiguousarray(result.cutout_preview_image)
        h_out, w_out = rgba.shape[:2]
        yy, xx = np.mgrid[0:h_out, 0:w_out]
        checker = np.where(((xx // 16) + (yy // 16)) % 2 == 0, 236, 208).astype(np.float32)
        bg = np.stack((checker, checker, checker), axis=-1)
        alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
        comp = np.clip(rgba[:, :, :3].astype(np.float32) * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
        comp = np.ascontiguousarray(comp)
        qimg = QImage(
            comp.data,
            w_out,
            h_out,
            w_out * 3,
            QImage.Format.Format_RGB888,
        ).copy()
        pix_item = QGraphicsPixmapItem(QPixmap.fromImage(qimg))
        pix_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        pix_item.setPos(0.0, -float(h_out - 1))
        mesh_group.addToGroup(pix_item)
    elif result.smooth_shading_image is not None and result.point_mesh is not None:
        rgb = np.ascontiguousarray(result.smooth_shading_image)
        h_out, w_out = rgb.shape[:2]
        qimg = QImage(
            rgb.data,
            w_out,
            h_out,
            w_out * 3,
            QImage.Format.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(qimg)
        w_src, h_src = result.point_mesh.image_size
        pix_item = QGraphicsPixmapItem(pixmap)
        pix_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        pix_item.setScale(w_src / float(w_out))
        pix_item.setPos(0.0, -float(h_src - 1))
        mesh_group.addToGroup(pix_item)
    elif result.point_mesh is not None:
        mesh = result.point_mesh
        m_pts = mesh.point_set.points
        for tri_idx, (i0, i1, i2) in enumerate(mesh.triangles):
            a, b, c = int(i0), int(i1), int(i2)
            r_col, g_col, b_col = (int(v) for v in mesh.face_colors[tri_idx])
            color = QColor(r_col, g_col, b_col)
            pen = QPen(color)
            pen.setCosmetic(True)
            pen.setWidthF(0.75)
            qpoly = QPolygonF(
                [
                    QPointF(float(m_pts[a, 0]), -float(m_pts[a, 1])),
                    QPointF(float(m_pts[b, 0]), -float(m_pts[b, 1])),
                    QPointF(float(m_pts[c, 0]), -float(m_pts[c, 1])),
                ]
            )
            poly_item = QGraphicsPolygonItem(qpoly)
            poly_item.setPen(pen)
            poly_item.setBrush(QBrush(color))
            mesh_group.addToGroup(poly_item)
            triangle_items.append(poly_item)
            for v_idx in (a, b, c):
                vert_to_triangles.setdefault(v_idx, []).append(tri_idx)

    # 1. Neighbor edges layer (batched into a single QPainterPath for fast UI rendering)
    if result.neighbor_graph.edge_count > 0 and len(pts) > 0:
        edge_pen = QPen(QColor("#8892a0"), 0.0)
        edge_pen.setCosmetic(True)
        edge_pen.setWidthF(1.0)
        edge_path = QPainterPath()
        for idx_a, idx_b in result.neighbor_graph.edges:
            edge_path.moveTo(float(pts[idx_a, 0]), -float(pts[idx_a, 1]))
            edge_path.lineTo(float(pts[idx_b, 0]), -float(pts[idx_b, 1]))
        edge_item = QGraphicsPathItem(edge_path)
        edge_item.setPen(edge_pen)
        edges_group.addToGroup(edge_item)

    # 2. Raw points layer
    point_pen = QPen(Qt.PenStyle.NoPen)
    point_brush = QBrush(QColor("#2b5b84"))
    point_items: list[QGraphicsEllipseItem] = []
    for x, y in pts:
        dot = QGraphicsEllipseItem(
            float(x) - radius,
            -float(y) - radius,
            radius * 2.0,
            radius * 2.0,
        )
        dot.setPen(point_pen)
        dot.setBrush(point_brush)
        points_group.addToGroup(dot)
        point_items.append(dot)

    # 3. Clusters + noise layer (skip duplicating thousands of dots when PointMesh/Smooth has 1 cluster)
    if result.point_mesh is None:
        labels = result.cluster_result.labels
        noise_brush = QBrush(QColor("#999999"))
        for idx, (x, y) in enumerate(pts):
            label = int(labels[idx]) if idx < len(labels) else NOISE_LABEL
            if label == NOISE_LABEL:
                brush = noise_brush
                r = radius * 0.75
            else:
                color = QColor(CLUSTER_PALETTE[label % len(CLUSTER_PALETTE)])
                brush = QBrush(color)
                r = radius * 1.1
            dot = QGraphicsEllipseItem(float(x) - r, -float(y) - r, r * 2.0, r * 2.0)
            dot.setPen(point_pen)
            dot.setBrush(brush)
            clusters_group.addToGroup(dot)

    # 4. Extracted boundaries & vector outlines layer
    outline_items: list[QGraphicsPathItem] = []
    outline_offsets: list[tuple[int, int]] = []
    if result.outline_doc is not None:
        offset = 0
        for outline in result.outline_doc.paths:
            sr, sg, sb = outline.stroke_color
            stroke_pen = QPen(QColor(sr, sg, sb))
            stroke_pen.setCosmetic(True)
            stroke_pen.setWidthF(0.6 if outline.layer == "regions" else 1.5)

            if outline.fill_color is not None and outline.closed:
                fr, fg, fb = outline.fill_color
                fill_color = QColor(fr, fg, fb)
                fill_color.setAlpha(235)
                fill_brush = QBrush(fill_color)
            else:
                fill_brush = QBrush(Qt.BrushStyle.NoBrush)

            qpath = _outline_to_qpainter_path(outline)
            path_item = QGraphicsPathItem(qpath)
            path_item.setPen(stroke_pen)
            path_item.setBrush(fill_brush)
            boundaries_group.addToGroup(path_item)
            outline_items.append(path_item)

            count = len(outline.point_set)
            outline_offsets.append((offset, offset + count))
            offset += count

    for idx, shape in enumerate(result.cleaned_shapes):
        # Halftone dots are already rendered cleanly & quickly in laser_preview_image.
        if (
            shape.shape_type == "halftone_dot"
            and preview_mode == "laser"
            and result.laser_preview_image is not None
        ):
            continue
        default_color = QColor(CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)])
        stroke_hex = shape.style.get("stroke")
        fill_hex = shape.style.get("fill")
        stroke_width = float(shape.style.get("stroke_width", 2.2))
        fill_opacity = float(shape.style.get("fill_opacity", 0.2))

        stroke_color = QColor(str(stroke_hex)) if stroke_hex else default_color
        stroke_pen = QPen(stroke_color)
        stroke_pen.setCosmetic(True)
        stroke_pen.setWidthF(stroke_width)

        if fill_hex == "none":
            fill_brush = QBrush(Qt.BrushStyle.NoBrush)
        else:
            fill_color = QColor(str(fill_hex)) if fill_hex else QColor(default_color)
            fill_color.setAlpha(max(0, min(255, int(round(fill_opacity * 255)))))
            fill_brush = QBrush(fill_color)

        for poly in shape.polygons():
            path = QPainterPath()
            path.setFillRule(Qt.FillRule.OddEvenFill)
            ext_qpoly = QPolygonF(
                [QPointF(float(x), -float(y)) for x, y in poly.exterior.coords]
            )
            path.addPolygon(ext_qpoly)
            for interior in poly.interiors:
                hole_qpoly = QPolygonF(
                    [QPointF(float(x), -float(y)) for x, y in interior.coords]
                )
                path.addPolygon(hole_qpoly)

            path_item = QGraphicsPathItem(path)
            path_item.setPen(stroke_pen)
            path_item.setBrush(fill_brush)
            boundaries_group.addToGroup(path_item)

    if result.score_strokes:
        score_pen = QPen(QColor("#ff0000"))
        score_pen.setCosmetic(True)
        score_pen.setWidthF(1.3)
        score_path = QPainterPath()
        for stroke in result.score_strokes:
            s_pts = stroke.points
            if len(s_pts) < 2:
                continue
            score_path.moveTo(float(s_pts[0, 0]), -float(s_pts[0, 1]))
            for x, y in s_pts[1:]:
                score_path.lineTo(float(x), -float(y))
            if stroke.closed:
                score_path.closeSubpath()
        score_item = QGraphicsPathItem(score_path)
        score_item.setPen(score_pen)
        score_item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        boundaries_group.addToGroup(score_item)

    scene.addItem(mesh_group)
    scene.addItem(edges_group)
    scene.addItem(points_group)
    scene.addItem(clusters_group)
    scene.addItem(boundaries_group)

    return CanvasLayers(
        points_group=points_group,
        edges_group=edges_group,
        clusters_group=clusters_group,
        boundaries_group=boundaries_group,
        mesh_group=mesh_group,
        point_items=point_items,
        triangle_items=triangle_items,
        vert_to_triangles=vert_to_triangles,
        outline_items=outline_items,
        outline_offsets=outline_offsets,
        point_radius=radius,
    )
