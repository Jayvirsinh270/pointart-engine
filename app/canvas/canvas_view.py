"""Interactive zoomable and pannable QGraphicsView canvas."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter, QWheelEvent
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView, QWidget


class CanvasView(QGraphicsView):
    """2D graphics canvas supporting smooth mouse-wheel zoom and click-drag panning."""

    ZOOM_FACTOR = 1.15

    def __init__(self, scene: QGraphicsScene, parent: QWidget | None = None) -> None:
        super().__init__(scene, parent)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(Qt.GlobalColor.white)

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
