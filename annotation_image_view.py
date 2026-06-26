from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPaintEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget


class AnnotationImageView(QWidget):
    leftActionRequested = Signal(float, float, int)
    rightActionRequested = Signal(float, float, int)
    lineActionRequested = Signal(float, float, float, float, int)

    def __init__(self) -> None:
        super().__init__()
        self._image_pixmap: QPixmap | None = None
        self._overlay_pixmap: QPixmap | None = None
        self._target_rect = QRectF()
        self._image_width = 0
        self._image_height = 0
        self._hover_point: QPointF | None = None
        self._cursor_size = 50
        self._cursor_multiplier = 1.0
        self._line_drawing_enabled = False
        self._drag_line_start: QPointF | None = None
        self._drag_line_end: QPointF | None = None
        self._red_points: list[tuple[float, float]] = []
        self._green_points: list[tuple[float, float]] = []
        self._blue_points: list[tuple[float, float]] = []
        self.setMinimumSize(640, 480)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def _image_pixels_to_widget_half_size(self, image_pixels: float) -> tuple[float, float]:
        if self._image_width <= 0 or self._image_height <= 0 or self._target_rect.isEmpty():
            return 0.0, 0.0
        half_image_pixels = image_pixels / 2.0
        half_size_x = (half_image_pixels / self._image_width) * self._target_rect.width()
        half_size_y = (half_image_pixels / self._image_height) * self._target_rect.height()
        return half_size_x, half_size_y

    def set_cursor_size(self, cursor_size: int) -> None:
        self._cursor_size = max(16, int(cursor_size))
        self.update()

    def set_line_drawing_enabled(self, enabled: bool) -> None:
        self._line_drawing_enabled = bool(enabled)
        self._drag_line_start = None
        self._drag_line_end = None
        self.update()

    def set_content(self, image_rgb, overlay_rgba) -> None:
        self._image_width = int(image_rgb.shape[1])
        self._image_height = int(image_rgb.shape[0])
        image_q = QImage(
            image_rgb.data,
            image_rgb.shape[1],
            image_rgb.shape[0],
            image_rgb.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        overlay_q = QImage(
            overlay_rgba.data,
            overlay_rgba.shape[1],
            overlay_rgba.shape[0],
            overlay_rgba.strides[0],
            QImage.Format.Format_RGBA8888,
        ).copy()
        self._image_pixmap = QPixmap.fromImage(image_q)
        self._overlay_pixmap = QPixmap.fromImage(overlay_q)
        self.update()

    def set_points(
        self,
        red_points: list[tuple[float, float]],
        green_points: list[tuple[float, float]],
        blue_points: list[tuple[float, float]],
    ) -> None:
        self._red_points = red_points
        self._green_points = green_points
        self._blue_points = blue_points
        self.update()

    def clear(self) -> None:
        self._image_pixmap = None
        self._overlay_pixmap = None
        self._image_width = 0
        self._image_height = 0
        self._hover_point = None
        self._red_points = []
        self._green_points = []
        self._blue_points = []
        self._drag_line_start = None
        self._drag_line_end = None
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101418"))
        if self._image_pixmap is None:
            painter.setPen(QColor("#d8dee9"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No annotation image loaded")
            return
        self._target_rect = self._build_target_rect(self._image_pixmap.width(), self._image_pixmap.height())
        target = self._target_rect.toRect()
        painter.drawPixmap(target, self._image_pixmap)
        if self._overlay_pixmap is not None:
            painter.drawPixmap(target, self._overlay_pixmap)
        self._draw_point_group(painter, self._red_points, QColor(255, 80, 80), draw_cross=False)
        self._draw_point_group(painter, self._green_points, QColor(60, 240, 100), draw_cross=False)
        self._draw_point_group(painter, self._blue_points, QColor(100, 180, 255), draw_cross=True)
        self._draw_drag_line(painter)
        self._draw_hover_square(painter)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._hover_point = self._widget_to_image(event.position())
        self._update_modifier_multiplier(event.modifiers())
        if self._line_drawing_enabled and self._drag_line_start is not None:
            self._drag_line_end = self._hover_point
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hover_point = None
        self._drag_line_end = None if self._drag_line_start is None else self._drag_line_end
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        point = self._widget_to_image(event.position())
        if point is None:
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self._update_modifier_multiplier(event.modifiers())
        effective_cursor_size = self._effective_cursor_size()
        if event.button() == Qt.MouseButton.LeftButton:
            if self._line_drawing_enabled:
                self._drag_line_start = point
                self._drag_line_end = point
                self.update()
                return
            self.leftActionRequested.emit(point.x(), point.y(), effective_cursor_size)
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.rightActionRequested.emit(point.x(), point.y(), effective_cursor_size)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        point = self._widget_to_image(event.position())
        self._update_modifier_multiplier(event.modifiers())
        effective_cursor_size = self._effective_cursor_size()
        if self._line_drawing_enabled and event.button() == Qt.MouseButton.LeftButton and self._drag_line_start is not None:
            if point is not None:
                self._drag_line_end = point
            if self._drag_line_end is not None:
                self.lineActionRequested.emit(
                    self._drag_line_start.x(),
                    self._drag_line_start.y(),
                    self._drag_line_end.x(),
                    self._drag_line_end.y(),
                    effective_cursor_size,
                )
            self._drag_line_start = None
            self._drag_line_end = None
            self.update()
            return
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._image_pixmap is not None:
            self._target_rect = self._build_target_rect(self._image_pixmap.width(), self._image_pixmap.height())

    def keyPressEvent(self, event) -> None:
        self._update_modifier_multiplier(event.modifiers())
        self.update()
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        self._update_modifier_multiplier(event.modifiers())
        self.update()
        super().keyReleaseEvent(event)

    def _build_target_rect(self, image_width: int, image_height: int) -> QRectF:
        available = self.rect().adjusted(8, 8, -8, -8)
        scale = min(available.width() / image_width, available.height() / image_height)
        draw_width = image_width * scale
        draw_height = image_height * scale
        x_pos = available.x() + (available.width() - draw_width) / 2.0
        y_pos = available.y() + (available.height() - draw_height) / 2.0
        return QRectF(x_pos, y_pos, draw_width, draw_height)

    def _widget_to_image(self, widget_point: QPointF) -> QPointF | None:
        if self._image_pixmap is None or self._target_rect.isEmpty():
            return None
        if not self._target_rect.contains(widget_point):
            return None
        rel_x = (widget_point.x() - self._target_rect.x()) / self._target_rect.width()
        rel_y = (widget_point.y() - self._target_rect.y()) / self._target_rect.height()
        return QPointF(rel_x * self._image_width, rel_y * self._image_height)

    def _image_to_widget(self, image_point: tuple[float, float]) -> QPointF:
        rel_x = image_point[0] / self._image_width
        rel_y = image_point[1] / self._image_height
        return QPointF(
            self._target_rect.x() + rel_x * self._target_rect.width(),
            self._target_rect.y() + rel_y * self._target_rect.height(),
        )

    def _draw_hover_square(self, painter: QPainter) -> None:
        if self._hover_point is None or self._image_width <= 0 or self._image_height <= 0 or (
            self._line_drawing_enabled and self._drag_line_start is not None
        ):
            return
        widget_center = self._image_to_widget((self._hover_point.x(), self._hover_point.y()))
        effective_cursor_size = self._effective_cursor_size()
        half_size_x = (effective_cursor_size / self._image_width) * self._target_rect.width() / 2.0
        half_size_y = (effective_cursor_size / self._image_height) * self._target_rect.height() / 2.0
        painter.setPen(QPen(QColor("#ffffff"), 2, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(widget_center.x() - half_size_x, widget_center.y() - half_size_y, half_size_x * 2.0, half_size_y * 2.0))

    def _draw_point_group(self, painter: QPainter, points: list[tuple[float, float]], color: QColor, *, draw_cross: bool) -> None:
        if self._image_width <= 0 or self._image_height <= 0:
            return
        for point in points:
            widget_point = self._image_to_widget(point)
            half_size_x, half_size_y = self._image_pixels_to_widget_half_size(12.0)
            if draw_cross:
                painter.setPen(QPen(color, 1))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawLine(int(round(widget_point.x() - half_size_x)), int(widget_point.y()), int(round(widget_point.x() + half_size_x)), int(widget_point.y()))
                painter.drawLine(int(widget_point.x()), int(round(widget_point.y() - half_size_y)), int(widget_point.x()), int(round(widget_point.y() + half_size_y)))
            else:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                painter.drawEllipse(QRectF(widget_point.x() - half_size_x, widget_point.y() - half_size_y, half_size_x * 2.0, half_size_y * 2.0))

    def _draw_drag_line(self, painter: QPainter) -> None:
        if not self._line_drawing_enabled or self._drag_line_start is None or self._drag_line_end is None or self._image_width <= 0 or self._image_height <= 0:
            return
        start_widget = self._image_to_widget((self._drag_line_start.x(), self._drag_line_start.y()))
        end_widget = self._image_to_widget((self._drag_line_end.x(), self._drag_line_end.y()))
        half_size_x, half_size_y = self._image_pixels_to_widget_half_size(float(self._effective_cursor_size()))
        painter.setPen(QPen(QColor("#80ff80"), 2, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawLine(start_widget, end_widget)
        painter.drawEllipse(QRectF(start_widget.x() - half_size_x, start_widget.y() - half_size_y, half_size_x * 2.0, half_size_y * 2.0))
        painter.drawEllipse(QRectF(end_widget.x() - half_size_x, end_widget.y() - half_size_y, half_size_x * 2.0, half_size_y * 2.0))

    def _effective_cursor_size(self) -> int:
        return max(16, int(round(self._cursor_size * self._cursor_multiplier)))

    def _update_modifier_multiplier(self, modifiers: Qt.KeyboardModifier) -> None:
        if bool(modifiers & Qt.KeyboardModifier.AltModifier):
            self._cursor_multiplier = 8.0
        elif bool(modifiers & Qt.KeyboardModifier.ControlModifier):
            self._cursor_multiplier = 4.0
        elif bool(modifiers & Qt.KeyboardModifier.ShiftModifier):
            self._cursor_multiplier = 2.0
        else:
            self._cursor_multiplier = 1.0
