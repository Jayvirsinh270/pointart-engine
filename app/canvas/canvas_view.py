"""Interactive zoomable and pannable QGraphicsView canvas."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QWidget,
)


class CanvasView(QGraphicsView):
    """2D graphics canvas supporting zoom, pan, point-warp, and stroke drawing."""

    ZOOM_FACTOR = 1.15
    drag_started = Signal(float, float)
    warp_dragged = Signal(float, float, float, float)
    stroke_drawn = Signal(object)
    dot_add_requested = Signal(float, float)
    dot_delete_requested = Signal(float, float)
    brush_radius_adjusted = Signal(float)

    def __init__(self, scene: QGraphicsScene, parent: QWidget | None = None) -> None:
        super().__init__(scene, parent)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate)
        self.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontAdjustForAntialiasing, True)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(Qt.GlobalColor.white)
        self.setMouseTracking(True)

        self._tool_mode = "pan"  # "pan", "warp", "draw", or "edit_dots"
        self._brush_radius = 25.0
        self._points_ref: np.ndarray | None = None
        self._is_dragging = False
        self._is_right_panning = False
        self._last_pan_pos: QPoint | None = None
        self._last_cart_pos: tuple[float, float] | None = None
        self._brush_circle: QGraphicsEllipseItem | None = None
        self._hover_ring: QGraphicsEllipseItem | None = None
        self._draw_points: list[tuple[float, float]] = []
        self._draw_preview: QGraphicsPathItem | None = None

    def set_brush_radius(self, radius: float) -> None:
        """Set the proportional warp radius in scene units."""
        self._brush_radius = max(0.0, float(radius))
        if self._last_cart_pos is not None:
            self._update_brush_circle(*self._last_cart_pos)

    def set_tool_mode(self, mode: str) -> None:
        """Set active canvas tool: ``'pan'``, ``'warp'``, or ``'draw'``."""
        self._tool_mode = mode
        self._is_dragging = False
        self._last_cart_pos = None
        self._draw_points = []
        self._clear_draw_preview()
        if mode == "pan":
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.unsetCursor()
            self._hide_brush_circle()
            self._hide_hover_ring()
        else:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)
            if mode in ("draw", "edit_dots"):
                self._hide_brush_circle()
            if mode == "draw":
                self._hide_hover_ring()

    def set_edit_mode(self, enabled: bool) -> None:
        """Backward-compatible helper toggling between 'warp' and 'pan'."""
        self.set_tool_mode("warp" if enabled else "pan")

    def set_editable_points(self, points: np.ndarray | None) -> None:
        """Set the (N, 2) cartesian_2d point array used for interactive editing."""
        self._points_ref = points
        self._is_dragging = False
        self._brush_circle = None
        self._hover_ring = None
        self._draw_preview = None

    def _hide_brush_circle(self) -> None:
        if self._brush_circle is not None and self._brush_circle.scene() is self.scene():
            self._brush_circle.setVisible(False)

    def _hide_hover_ring(self) -> None:
        if self._hover_ring is not None and self._hover_ring.scene() is self.scene():
            self._hover_ring.setVisible(False)

    def _update_hover_ring(self, cx: float, cy: float) -> None:
        if (
            self._tool_mode not in ("warp", "edit_dots")
            or self._points_ref is None
            or len(self._points_ref) == 0
        ):
            self._hide_hover_ring()
            return

        dists_sq = (self._points_ref[:, 0] - cx) ** 2 + (self._points_ref[:, 1] - cy) ** 2
        nearest = int(np.argmin(dists_sq))
        px = float(self._points_ref[nearest, 0])
        py = float(self._points_ref[nearest, 1])

        screen_pt = self.mapFromScene(px, -py)
        cursor_pt = self.mapFromScene(cx, -cy)
        if (screen_pt.x() - cursor_pt.x()) ** 2 + (screen_pt.y() - cursor_pt.y()) ** 2 > 18.0**2:
            self._hide_hover_ring()
            return

        if self._hover_ring is None or self._hover_ring.scene() is not self.scene():
            pen = QPen(QColor("#00aaff"))
            pen.setCosmetic(True)
            pen.setWidthF(2.0)
            ring = QGraphicsEllipseItem()
            ring.setPen(pen)
            ring.setZValue(11.0)
            self.scene().addItem(ring)
            self._hover_ring = ring

        # Size hover ring cleanly relative to current zoom
        r = max(2.0, 6.0 / max(self.transform().m11(), 0.25))
        self._hover_ring.setRect(px - r, -py - r, r * 2.0, r * 2.0)
        self._hover_ring.setVisible(True)

    def _clear_draw_preview(self) -> None:
        if self._draw_preview is not None and self._draw_preview.scene() is self.scene():
            self.scene().removeItem(self._draw_preview)
        self._draw_preview = None

    def _update_brush_circle(self, cx: float, cy: float) -> None:
        if self._tool_mode != "warp" or self._brush_radius <= 0.0:
            self._hide_brush_circle()
            return
        if self._brush_circle is None or self._brush_circle.scene() is not self.scene():
            pen = QPen(QColor("#ff5500"))
            pen.setStyle(Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            pen.setWidthF(1.5)
            circle = QGraphicsEllipseItem()
            circle.setPen(pen)
            circle.setZValue(10.0)
            self.scene().addItem(circle)
            self._brush_circle = circle
        r = self._brush_radius
        self._brush_circle.setRect(cx - r, -cy - r, r * 2.0, r * 2.0)
        self._brush_circle.setVisible(True)

    def _update_draw_preview(self) -> None:
        if len(self._draw_points) < 2:
            return
        path = QPainterPath()
        path.moveTo(self._draw_points[0][0], -self._draw_points[0][1])
        for x, y in self._draw_points[1:]:
            path.lineTo(x, -y)
        if self._draw_preview is None or self._draw_preview.scene() is not self.scene():
            pen = QPen(QColor("#111111"))
            pen.setCosmetic(True)
            pen.setWidthF(2.0)
            item = QGraphicsPathItem()
            item.setPen(pen)
            item.setZValue(9.0)
            self.scene().addItem(item)
            self._draw_preview = item
        self._draw_preview.setPath(path)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._is_right_panning = True
            self._last_pan_pos = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.position().toPoint())
            cx, cy = float(scene_pos.x()), -float(scene_pos.y())
            if self._tool_mode == "warp" and self._points_ref is not None and len(self._points_ref) > 0:
                self._is_dragging = True
                self._last_cart_pos = (cx, cy)
                self._update_brush_circle(cx, cy)
                self.drag_started.emit(cx, cy)
                event.accept()
                return
            if self._tool_mode == "draw":
                self._is_dragging = True
                self._draw_points = [(cx, cy)]
                event.accept()
                return
            if self._tool_mode == "edit_dots":
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    self.dot_delete_requested.emit(cx, cy)
                else:
                    self.dot_add_requested.emit(cx, cy)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._is_right_panning and self._last_pan_pos is not None:
            curr = event.position().toPoint()
            delta = curr - self._last_pan_pos
            self._last_pan_pos = curr
            h_bar = self.horizontalScrollBar()
            v_bar = self.verticalScrollBar()
            h_bar.setValue(h_bar.value() - delta.x())
            v_bar.setValue(v_bar.value() - delta.y())
            event.accept()
            return

        scene_pos = self.mapToScene(event.position().toPoint())
        cx, cy = float(scene_pos.x()), -float(scene_pos.y())

        if self._tool_mode == "warp":
            self._update_brush_circle(cx, cy)
            self._update_hover_ring(cx, cy)
            if self._is_dragging and self._last_cart_pos is not None:
                prev_x, prev_y = self._last_cart_pos
                dx = cx - prev_x
                dy = cy - prev_y
                if abs(dx) > 1e-9 or abs(dy) > 1e-9:
                    self.warp_dragged.emit(prev_x, prev_y, dx, dy)
                    self._last_cart_pos = (cx, cy)
                event.accept()
                return
        elif self._tool_mode == "edit_dots":
            self._update_hover_ring(cx, cy)
            event.accept()
            return
        elif self._tool_mode == "draw" and self._is_dragging:
            last_x, last_y = self._draw_points[-1]
            if (cx - last_x) ** 2 + (cy - last_y) ** 2 >= 9.0:
                self._draw_points.append((cx, cy))
                self._update_draw_preview()
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._is_right_panning and event.button() in (
            Qt.MouseButton.RightButton,
            Qt.MouseButton.MiddleButton,
        ):
            self._is_right_panning = False
            self._last_pan_pos = None
            if self._tool_mode == "pan":
                self.unsetCursor()
            else:
                self.setCursor(Qt.CursorShape.CrossCursor)
            event.accept()
            return

        if self._is_dragging and event.button() == Qt.MouseButton.LeftButton:
            self._is_dragging = False
            if self._tool_mode == "draw" and len(self._draw_points) >= 2:
                pts = list(self._draw_points)
                self._draw_points = []
                self._clear_draw_preview()
                self.stroke_drawn.emit(pts)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Zoom around cursor, or adjust Warp Radius when Ctrl is held."""
        delta = event.angleDelta().y()
        if delta == 0:
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            step = 5.0 if delta > 0 else -5.0
            new_radius = max(0.0, min(500.0, self._brush_radius + step))
            self.set_brush_radius(new_radius)
            self.brush_radius_adjusted.emit(new_radius)
            event.accept()
            return
        factor = self.ZOOM_FACTOR if delta > 0 else 1.0 / self.ZOOM_FACTOR
        self.scale(factor, factor)

    def fit_contents(self) -> None:
        """Fit all visible scene items comfortably inside the viewport."""
        rect = self.scene().itemsBoundingRect()
        if rect.isNull() or rect.width() <= 0 or rect.height() <= 0:
            return
        margin_x = rect.width() * 0.08
        margin_y = rect.height() * 0.08
        padded = rect.adjusted(-margin_x, -margin_y, margin_x, margin_y)
        self.fitInView(padded, Qt.AspectRatioMode.KeepAspectRatio)
