"""Interactive zoomable and pannable QGraphicsView canvas."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QMouseEvent, QPainter, QWheelEvent
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView, QWidget


class CanvasView(QGraphicsView):
    """2D graphics canvas supporting zoom, pan, and interactive point dragging."""

    ZOOM_FACTOR = 1.15
    point_dragged = Signal(int, float, float)

    def __init__(self, scene: QGraphicsScene, parent: QWidget | None = None) -> None:
        super().__init__(scene, parent)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(Qt.GlobalColor.white)

        self._edit_mode = False
        self._points_ref: np.ndarray | None = None
        self._dragging_idx: int | None = None

    def set_edit_mode(self, enabled: bool) -> None:
        """Toggle between pan mode and drag-points-to-edit mode."""
        self._edit_mode = bool(enabled)
        self._dragging_idx = None
        if self._edit_mode:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.unsetCursor()

    def set_editable_points(self, points: np.ndarray | None) -> None:
        """Set the (N, 2) cartesian_2d point array used for nearest-point picking."""
        self._points_ref = points
        self._dragging_idx = None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            self._edit_mode
            and event.button() == Qt.MouseButton.LeftButton
            and self._points_ref is not None
            and len(self._points_ref) > 0
        ):
            scene_pos = self.mapToScene(event.position().toPoint())
            cx, cy = float(scene_pos.x()), -float(scene_pos.y())
            dists_sq = (self._points_ref[:, 0] - cx) ** 2 + (self._points_ref[:, 1] - cy) ** 2
            nearest = int(np.argmin(dists_sq))
            # Allow picking within a comfortable screen-space radius (~14 px)
            p1 = self.mapFromScene(float(self._points_ref[nearest, 0]), -float(self._points_ref[nearest, 1]))
            dx = p1.x() - event.position().x()
            dy = p1.y() - event.position().y()
            if dx * dx + dy * dy <= 14.0 * 14.0:
                self._dragging_idx = nearest
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._edit_mode and self._dragging_idx is not None:
            scene_pos = self.mapToScene(event.position().toPoint())
            cx, cy = float(scene_pos.x()), -float(scene_pos.y())
            self.point_dragged.emit(self._dragging_idx, cx, cy)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._edit_mode and self._dragging_idx is not None:
            self._dragging_idx = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Zoom in or out around the mouse cursor on wheel scroll."""
        delta = event.angleDelta().y()
        if delta == 0:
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
