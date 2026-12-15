"""Builders for separate visual layers (points, edges, clusters, boundaries) in QGraphicsScene."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QPen, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItemGroup,
    QGraphicsLineItem,
    QGraphicsPathItem,
    QGraphicsScene,
)
from PySide6.QtGui import QPainterPath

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
    """References to the four toggleable QGraphicsItemGroup layers in the scene."""

    points_group: QGraphicsItemGroup
    edges_group: QGraphicsItemGroup
    clusters_group: QGraphicsItemGroup
    boundaries_group: QGraphicsItemGroup

    def set_visibility(
        self,
        *,
        show_points: bool,
        show_edges: bool,
        show_clusters: bool,
        show_boundaries: bool,
    ) -> None:
        """Toggle visibility of each intermediate visual layer independently."""
        self.points_group.setVisible(show_points)
        self.edges_group.setVisible(show_edges)
        self.clusters_group.setVisible(show_clusters)
        self.boundaries_group.setVisible(show_boundaries)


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
) -> CanvasLayers:
    """Populate ``scene`` with separate layers for points, edges, clusters, and boundaries.

    Converts ``cartesian_2d`` (+Y upward) coordinates into QGraphicsScene (+Y downward)
    by negating the Y coordinate.
    """
    scene.clear()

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

    # 1. Neighbor edges layer
    if result.neighbor_graph.edge_count > 0 and len(pts) > 0:
        edge_pen = QPen(QColor("#8892a0"), 0.0)
        edge_pen.setCosmetic(True)
        edge_pen.setWidthF(1.0)
        for idx_a, idx_b in result.neighbor_graph.edges:
            x1, y1 = float(pts[idx_a, 0]), -float(pts[idx_a, 1])
            x2, y2 = float(pts[idx_b, 0]), -float(pts[idx_b, 1])
            line_item = QGraphicsLineItem(x1, y1, x2, y2)
            line_item.setPen(edge_pen)
            edges_group.addToGroup(line_item)

    # 2. Raw points layer
    point_pen = QPen(Qt.PenStyle.NoPen)
    point_brush = QBrush(QColor("#2b5b84"))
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

    # 3. Clusters + noise layer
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

    # 4. Extracted boundaries layer
    for idx, shape in enumerate(result.cleaned_shapes):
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

    scene.addItem(edges_group)
    scene.addItem(points_group)
    scene.addItem(clusters_group)
    scene.addItem(boundaries_group)

    return CanvasLayers(
        points_group=points_group,
        edges_group=edges_group,
        clusters_group=clusters_group,
        boundaries_group=boundaries_group,
    )
