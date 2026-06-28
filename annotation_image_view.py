from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeyEvent, QMouseEvent, QPaintEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QWidget


class AnnotationImageView(QWidget):
    IGNORE_BASE_CURSOR_SIZE = 50

    leftActionRequested = Signal(float, float, int, bool)
    rightActionRequested = Signal(float, float, int, bool)
    hoverPointChanged = Signal(float, float)
    acceptSuggestionRequested = Signal(bool)
    cancelChainRequested = Signal()
    cycleSuggestionRequested = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self._image_pixmap: QPixmap | None = None
        self._overlay_pixmap: QPixmap | None = None
        self._target_rect = QRectF()
        self._image_width = 0
        self._image_height = 0
        self._hover_point: QPointF | None = None
        self._cursor_size = 12
        self._cursor_multiplier = 1.0
        self._line_drawing_enabled = False
        self._chain_point: tuple[float, float] | None = None
        self._candidate_points: list[tuple[float, float]] = []
        self._lines: list[dict] = []
        self._ignore_points: list[dict] = []
        self._suggested_lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self._highlight_line: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._default_point: tuple[float, float] | None = None
        self._secondary_point: tuple[float, float] | None = None
        self._hover_suggested_point: tuple[float, float] | None = None
        self.setMinimumSize(640, 480)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_cursor_size(self, cursor_size: int) -> None:
        self._cursor_size = max(12, int(cursor_size))
        self.update()

    def set_line_drawing_enabled(self, enabled: bool) -> None:
        self._line_drawing_enabled = bool(enabled)
        self.update()

    def set_active_chain_point(self, point: tuple[float, float] | None) -> None:
        self._chain_point = point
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

    def set_annotations(
        self,
        candidate_points: list[tuple[float, float]],
        lines: list[dict],
        ignore_points: list[dict],
        *,
        suggested_lines: list[tuple[tuple[float, float], tuple[float, float]]] | None = None,
        highlight_line: tuple[tuple[float, float], tuple[float, float]] | None = None,
        default_point: tuple[float, float] | None = None,
        secondary_point: tuple[float, float] | None = None,
        hover_suggested_point: tuple[float, float] | None = None,
    ) -> None:
        self._candidate_points = list(candidate_points)
        self._lines = list(lines)
        self._ignore_points = list(ignore_points)
        self._suggested_lines = [] if suggested_lines is None else list(suggested_lines)
        self._highlight_line = highlight_line
        self._default_point = default_point
        self._secondary_point = secondary_point
        self._hover_suggested_point = hover_suggested_point
        self.update()

    def clear(self) -> None:
        self._image_pixmap = None
        self._overlay_pixmap = None
        self._image_width = 0
        self._image_height = 0
        self._hover_point = None
        self._chain_point = None
        self._candidate_points = []
        self._lines = []
        self._ignore_points = []
        self._suggested_lines = []
        self._highlight_line = None
        self._default_point = None
        self._secondary_point = None
        self._hover_suggested_point = None
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        try:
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
            self._draw_suggested_lines(painter)
            self._draw_highlight_line(painter)
            self._draw_lines(painter)
            self._draw_candidate_points(painter)
            self._draw_default_point_cross(painter)
            self._draw_ignore_points(painter)
            self._draw_chain_preview(painter)
            self._draw_cursor(painter)
        finally:
            painter.end()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._hover_point = self._widget_to_image(event.position())
        self._update_modifier_multiplier(event.modifiers())
        if self._hover_point is not None:
            self.hoverPointChanged.emit(self._hover_point.x(), self._hover_point.y())
        self.update()

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self._hover_point = None
        self.hoverPointChanged.emit(-1.0, -1.0)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        point = self._widget_to_image(event.position())
        if point is None:
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self._update_modifier_multiplier(event.modifiers())
        ignore_mode = self._ignore_mode(event.modifiers())
        effective_cursor_size = self._effective_ignore_cursor_size() if ignore_mode else self._effective_cursor_size()
        if event.button() == Qt.MouseButton.LeftButton:
            self.leftActionRequested.emit(point.x(), point.y(), effective_cursor_size, bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier))
            return
        if event.button() == Qt.MouseButton.RightButton:
            if ignore_mode:
                self.rightActionRequested.emit(point.x(), point.y(), effective_cursor_size, True)
                return
            if self._line_drawing_enabled and self._chain_point is not None:
                self.cancelChainRequested.emit()
                return
            self.rightActionRequested.emit(point.x(), point.y(), effective_cursor_size, False)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt):
            self._update_modifier_multiplier(event.modifiers())
            self.update()
        if event.key() == Qt.Key.Key_Escape:
            self.cancelChainRequested.emit()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Tab:
            delta = -1 if bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 1
            self.cycleSuggestionRequested.emit(delta)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Space:
            self.acceptSuggestionRequested.emit(bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier))
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt):
            self._update_modifier_multiplier(event.modifiers())
            self.update()
        super().keyReleaseEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._image_pixmap is not None:
            self._target_rect = self._build_target_rect(self._image_pixmap.width(), self._image_pixmap.height())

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

    def _image_pixels_to_widget_size(self, image_pixels: float) -> tuple[float, float]:
        if self._image_width <= 0 or self._image_height <= 0 or self._target_rect.isEmpty():
            return 0.0, 0.0
        width = (image_pixels / self._image_width) * self._target_rect.width()
        height = (image_pixels / self._image_height) * self._target_rect.height()
        return width, height

    def _draw_highlight_line(self, painter: QPainter) -> None:
        if self._highlight_line is None or self._image_width <= 0 or self._image_height <= 0:
            return
        start_widget = self._image_to_widget(self._highlight_line[0])
        end_widget = self._image_to_widget(self._highlight_line[1])
        painter.setPen(QPen(QColor(80, 255, 140, 245), 5))
        painter.drawLine(start_widget, end_widget)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(80, 255, 140, 245))
        painter.drawEllipse(QRectF(start_widget.x() - 5.0, start_widget.y() - 5.0, 10.0, 10.0))
        painter.drawEllipse(QRectF(end_widget.x() - 5.0, end_widget.y() - 5.0, 10.0, 10.0))

    def _draw_suggested_lines(self, painter: QPainter) -> None:
        if self._image_width <= 0 or self._image_height <= 0:
            return
        density_pen = QPen(QColor(64, 224, 208, 235), 4, Qt.PenStyle.DotLine)
        for start_point, end_point in self._suggested_lines:
            start_widget = self._image_to_widget(start_point)
            end_widget = self._image_to_widget(end_point)
            painter.setPen(density_pen)
            painter.drawLine(start_widget, end_widget)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(64, 224, 208, 220))
            painter.drawEllipse(QRectF(start_widget.x() - 4.0, start_widget.y() - 4.0, 8.0, 8.0))
            painter.drawEllipse(QRectF(end_widget.x() - 4.0, end_widget.y() - 4.0, 8.0, 8.0))

    def _draw_lines(self, painter: QPainter) -> None:
        if self._image_width <= 0 or self._image_height <= 0:
            return
        endpoint_w, endpoint_h = self._image_pixels_to_widget_size(5.0)
        painter.setPen(QPen(QColor(60, 240, 100), 2))
        for line in self._lines:
            start_widget = self._image_to_widget((float(line["start"]["x"]), float(line["start"]["y"])))
            end_widget = self._image_to_widget((float(line["end"]["x"]), float(line["end"]["y"])))
            painter.drawLine(start_widget, end_widget)
            painter.setBrush(QColor(60, 240, 100))
            painter.drawEllipse(QRectF(start_widget.x() - endpoint_w / 2.0, start_widget.y() - endpoint_h / 2.0, endpoint_w, endpoint_h))
            painter.drawEllipse(QRectF(end_widget.x() - endpoint_w / 2.0, end_widget.y() - endpoint_h / 2.0, endpoint_w, endpoint_h))

    def _draw_candidate_points(self, painter: QPainter) -> None:
        if self._image_width <= 0 or self._image_height <= 0:
            return
        width, height = self._image_pixels_to_widget_size(10.0)
        for point in self._candidate_points:
            widget_point = self._image_to_widget(point)
            color = QColor(255, 80, 80)
            if self._default_point is not None and self._point_matches(point, self._default_point):
                color = QColor("#50ff8c")
            elif self._secondary_point is not None and self._point_matches(point, self._secondary_point):
                color = QColor("#f6a5c0")
            elif self._hover_suggested_point is not None and self._point_matches(point, self._hover_suggested_point):
                color = QColor("#fff3bf")
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(QRectF(widget_point.x() - width / 2.0, widget_point.y() - height / 2.0, width, height))

    def _draw_ignore_points(self, painter: QPainter) -> None:
        if self._image_width <= 0 or self._image_height <= 0:
            return
        width, height = self._image_pixels_to_widget_size(24.0)
        cross_w, cross_h = self._image_pixels_to_widget_size(12.0)
        painter.setPen(QPen(QColor(100, 180, 255, 220), 1))
        painter.setBrush(QColor(100, 180, 255, 45))
        for point in self._ignore_points:
            widget_point = self._image_to_widget((float(point["position"]["x"]), float(point["position"]["y"])))
            painter.drawRect(QRectF(widget_point.x() - width / 2.0, widget_point.y() - height / 2.0, width, height))
            painter.drawLine(
                int(round(widget_point.x() - cross_w / 2.0)),
                int(round(widget_point.y())),
                int(round(widget_point.x() + cross_w / 2.0)),
                int(round(widget_point.y())),
            )
            painter.drawLine(
                int(round(widget_point.x())),
                int(round(widget_point.y() - cross_h / 2.0)),
                int(round(widget_point.x())),
                int(round(widget_point.y() + cross_h / 2.0)),
            )

    def _draw_default_point_cross(self, painter: QPainter) -> None:
        if self._default_point is None or self._image_width <= 0 or self._image_height <= 0:
            return
        widget_point = self._image_to_widget(self._default_point)
        cross_w, cross_h = self._image_pixels_to_widget_size(18.0)
        painter.setPen(QPen(QColor(80, 255, 140, 255), 3))
        painter.drawLine(
            int(round(widget_point.x() - cross_w / 2.0)),
            int(round(widget_point.y())),
            int(round(widget_point.x() + cross_w / 2.0)),
            int(round(widget_point.y())),
        )
        painter.drawLine(
            int(round(widget_point.x())),
            int(round(widget_point.y() - cross_h / 2.0)),
            int(round(widget_point.x())),
            int(round(widget_point.y() + cross_h / 2.0)),
        )

    def _draw_chain_preview(self, painter: QPainter) -> None:
        if self._chain_point is None or self._hover_point is None or self._image_width <= 0 or self._image_height <= 0:
            return
        start_widget = self._image_to_widget(self._chain_point)
        end_widget = self._image_to_widget((self._hover_point.x(), self._hover_point.y()))
        painter.setPen(QPen(QColor("#80ff80"), 2, Qt.PenStyle.DashLine))
        painter.drawLine(start_widget, end_widget)

    def _draw_cursor(self, painter: QPainter) -> None:
        if self._hover_point is None or self._image_width <= 0 or self._image_height <= 0:
            return
        widget_center = self._image_to_widget((self._hover_point.x(), self._hover_point.y()))
        if self._ignore_mode(QApplication.keyboardModifiers()):
            width, height = self._image_pixels_to_widget_size(float(self._effective_ignore_cursor_size()))
            painter.setPen(QPen(QColor("#8fd3ff"), 2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(widget_center.x() - width / 2.0, widget_center.y() - height / 2.0, width, height))
            return
        width, height = self._image_pixels_to_widget_size(12.0)
        painter.setPen(QPen(QColor("#ffffff"), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QRectF(widget_center.x() - width / 2.0, widget_center.y() - height / 2.0, width, height))
        painter.setPen(QPen(QColor("#ffffff"), 2))
        painter.drawLine(
            int(round(widget_center.x() - width / 2.0)),
            int(round(widget_center.y())),
            int(round(widget_center.x() + width / 2.0)),
            int(round(widget_center.y())),
        )
        painter.drawLine(
            int(round(widget_center.x())),
            int(round(widget_center.y() - height / 2.0)),
            int(round(widget_center.x())),
            int(round(widget_center.y() + height / 2.0)),
        )

    @staticmethod
    def _ignore_mode(modifiers: Qt.KeyboardModifier) -> bool:
        return (
            bool(modifiers & Qt.KeyboardModifier.ControlModifier)
            or bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
            or bool(modifiers & Qt.KeyboardModifier.AltModifier)
        )

    def _effective_cursor_size(self) -> int:
        return max(12, int(round(self._cursor_size * self._cursor_multiplier)))

    def _effective_ignore_cursor_size(self) -> int:
        return int(round(self.IGNORE_BASE_CURSOR_SIZE * self._cursor_multiplier))

    def _update_modifier_multiplier(self, modifiers: Qt.KeyboardModifier) -> None:
        if bool(modifiers & Qt.KeyboardModifier.AltModifier):
            self._cursor_multiplier = 8.0
        elif bool(modifiers & Qt.KeyboardModifier.ControlModifier):
            self._cursor_multiplier = 4.0
        elif bool(modifiers & Qt.KeyboardModifier.ShiftModifier):
            self._cursor_multiplier = 2.0
        else:
            self._cursor_multiplier = 1.0

    @staticmethod
    def _point_matches(left: tuple[float, float], right: tuple[float, float]) -> bool:
        return int(round(left[0])) == int(round(right[0])) and int(round(left[1])) == int(round(right[1]))
