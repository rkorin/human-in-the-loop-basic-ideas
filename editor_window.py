from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget

from annotation_editor_service import AnnotationEditorService
from annotation_image_view import AnnotationImageView
from annotation_metadata_service import AnnotationMetadataService
from cached_proposals import CachedProposalData, CachedProposalService
from project_paths import ProjectPaths
from rgb_image_service import RgbImageService


class EditorWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Human-in-the-Loop Basic Ideas Editor")
        self.resize(1400, 900)
        self._image_paths: list[Path] = []
        self._current_image_path: Path | None = None
        self._proposal_cache: dict[Path, CachedProposalData | None] = {}
        self._green_points: dict[Path, list[tuple[float, float]]] = {}
        self._blue_points: dict[Path, list[tuple[float, float]]] = {}
        self._processed_flags: dict[Path, bool] = {}
        self._missing_icon = self._build_status_icon(QColor("#ff5a5f"))
        self._ready_icon = self._build_status_icon(QColor("#8b949e"))
        self._draft_icon = self._build_status_icon(QColor("#5fa8ff"))
        self._done_icon = self._build_status_icon(QColor("#f4b942"))
        self._annotated_icon = self._build_status_icon(QColor("#38d16a"))

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        title = QLabel("Annotation Editor")
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        toolbar.addWidget(title)
        toolbar.addStretch(1)
        toolbar.addWidget(QLabel("Threshold %"))
        self.threshold_input = QSpinBox()
        self.threshold_input.setRange(90, 99)
        self.threshold_input.setValue(99)
        self.threshold_input.valueChanged.connect(self._rebuild_current_view)
        toolbar.addWidget(self.threshold_input)
        toolbar.addWidget(QLabel("Cursor px"))
        self.cursor_input = QSpinBox()
        self.cursor_input.setRange(16, 1024)
        self.cursor_input.setSingleStep(8)
        self.cursor_input.setValue(50)
        self.cursor_input.valueChanged.connect(self._update_cursor_size)
        toolbar.addWidget(self.cursor_input)
        self.line_mode_checkbox = QCheckBox("Line drawing mode")
        self.line_mode_checkbox.toggled.connect(self._update_line_mode)
        toolbar.addWidget(self.line_mode_checkbox)
        self.save_button = QPushButton("Save (X)")
        self.save_button.clicked.connect(self._save_and_next)
        toolbar.addWidget(self.save_button)
        self.refresh_button = QPushButton("Refresh list")
        self.refresh_button.clicked.connect(self._reload_all)
        toolbar.addWidget(self.refresh_button)
        root.addLayout(toolbar)

        self.summary_label = QLabel("Annotated images: 0 / 0")
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)
        self.status_label = QLabel("Load an image to start editing.")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)
        left_layout.addWidget(QLabel("Files"))
        self.image_list = QListWidget()
        self.image_list.currentRowChanged.connect(self._on_row_changed)
        left_layout.addWidget(self.image_list, 1)
        splitter.addWidget(left_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        self.info_label = QLabel("No image selected.")
        self.info_label.setWordWrap(True)
        right_layout.addWidget(self.info_label)
        self.image_view = AnnotationImageView()
        self.image_view.leftActionRequested.connect(self._handle_left_click)
        self.image_view.rightActionRequested.connect(self._handle_right_click)
        self.image_view.lineActionRequested.connect(self._handle_line_draw)
        self.image_view.set_cursor_size(int(self.cursor_input.value()))
        right_layout.addWidget(self.image_view, 1)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 1020])
        root.addWidget(splitter, 1)

        self._save_shortcut = QShortcut(QKeySequence("X"), self)
        self._save_shortcut.activated.connect(self._save_and_next)
        self._reload_all()

    def _reload_all(self) -> None:
        selected_image = self._current_image_path
        self._image_paths = ProjectPaths.rgb_tif_files()
        self._proposal_cache = {path: data for path, data in self._proposal_cache.items() if path in self._image_paths}
        self._green_points = {}
        self._blue_points = {}
        self._processed_flags = {}
        self.image_list.clear()
        for image_path in self._image_paths:
            green_points, blue_points = AnnotationMetadataService.load_points(image_path)
            processed = AnnotationMetadataService.is_processed(image_path)
            self._green_points[image_path] = green_points
            self._blue_points[image_path] = blue_points
            self._processed_flags[image_path] = processed
            item = QListWidgetItem(self._list_item_text(image_path))
            item.setIcon(self._status_icon(image_path))
            item.setToolTip(self._build_tooltip(image_path))
            self.image_list.addItem(item)
        if not self._image_paths:
            self._current_image_path = None
            self.image_view.clear()
            self.info_label.setText("No rgb_*.tif files were found.")
            self.summary_label.setText("Annotated images: 0 / 0")
            self.status_label.setText(f"No source images were found in {ProjectPaths.SOLAR_DATA_DIR}")
            return
        self._update_summary_label()
        self._refresh_list_items()
        if selected_image in self._image_paths:
            self.image_list.setCurrentRow(self._image_paths.index(selected_image))
        else:
            next_row = self._find_next_unannotated_row(0)
            self.image_list.setCurrentRow(next_row if next_row is not None else 0)

    def _on_row_changed(self, row: int) -> None:
        if row < 0 or row >= len(self._image_paths):
            self._current_image_path = None
            self.image_view.clear()
            self.info_label.setText("No image selected.")
            return
        self._current_image_path = self._image_paths[row]
        self._rebuild_current_view()

    def _rebuild_current_view(self) -> None:
        if self._current_image_path is None:
            return
        image_path = self._current_image_path
        proposal_data = self._load_cached_proposals(image_path)
        if proposal_data is None:
            try:
                image_rgb = RgbImageService.load_rgb_array(image_path)
            except Exception as ex:
                self.image_view.clear()
                self.info_label.setText(f"Failed to load image: {image_path.name}")
                self.status_label.setText(f"Image load failed: {ex}")
                return
            overlay = np.zeros((image_rgb.shape[0], image_rgb.shape[1], 4), dtype=np.uint8)
            self.image_view.set_content(image_rgb, overlay)
            self.image_view.set_points([], self._green_points.get(image_path, []), self._blue_points.get(image_path, []))
            self.info_label.setText("\n".join(self._build_image_info_lines(image_path, proposal_data=None, red_count=0)))
            self.status_label.setText("Editing annotations without cached proposal points.")
            return
        visible_points = CachedProposalService.build_visible_points(proposal_data, int(self.threshold_input.value()))
        red_points = self._build_red_points(image_path, visible_points)
        overlay = CachedProposalService.build_overlay(proposal_data, visible_points)
        self.image_view.set_content(proposal_data.image_rgb, overlay)
        self.image_view.set_points(red_points, self._green_points.get(image_path, []), self._blue_points.get(image_path, []))
        self.info_label.setText("\n".join(self._build_image_info_lines(image_path, proposal_data=proposal_data, red_count=len(red_points))))
        self.status_label.setText("Cached proposal points loaded. Left click promotes visible red points to green.")

    def _handle_left_click(self, x_pos: float, y_pos: float, cursor_size: int) -> None:
        if self._current_image_path is None:
            return
        image_path = self._current_image_path
        proposal_data = self._load_cached_proposals(image_path)
        if proposal_data is None:
            self.status_label.setText("No cached proposal points are available for this image.")
            return
        visible_points = CachedProposalService.build_visible_points(proposal_data, int(self.threshold_input.value()))
        red_visible_points = self._build_red_visible_points(image_path, visible_points)
        selected_points = CachedProposalService.select_greedy_points(red_visible_points, (x_pos, y_pos), cursor_size, self._green_points.get(image_path, []))
        blue_points = [point for point in self._blue_points.get(image_path, []) if not AnnotationEditorService.point_in_cursor(point, x_pos, y_pos, cursor_size)]
        green_points = list(self._green_points.get(image_path, []))
        selected_points = AnnotationEditorService.filter_nonconflicting_new_points(selected_points, green_points)
        self._blue_points[image_path] = AnnotationEditorService.dedupe_exact_points(blue_points)
        if not selected_points:
            AnnotationMetadataService.save_metadata(
                image_path,
                processed=self._processed_flags.get(image_path, False),
                green_points=self._green_points.get(image_path, []),
                blue_points=self._blue_points[image_path],
            )
            self._rebuild_current_view()
            self.status_label.setText("No visible red points were promoted in the selected area.")
            return
        updated_green_points = list(green_points)
        updated_green_points.extend(selected_points)
        self._green_points[image_path] = AnnotationEditorService.dedupe_exact_points(updated_green_points)
        AnnotationMetadataService.save_metadata(
            image_path,
            processed=self._processed_flags.get(image_path, False),
            green_points=self._green_points[image_path],
            blue_points=self._blue_points[image_path],
        )
        self._rebuild_current_view()
        self.status_label.setText(f"Promoted {len(selected_points)} red points to green.")

    def _handle_right_click(self, x_pos: float, y_pos: float, cursor_size: int) -> None:
        if self._current_image_path is None:
            return
        image_path = self._current_image_path
        selected_points = AnnotationEditorService.build_ignore_points_for_cursor(x_pos, y_pos, cursor_size, self._blue_points.get(image_path, []))
        if not selected_points:
            return
        blue_points = list(self._blue_points.get(image_path, []))
        selected_points = AnnotationEditorService.filter_nonconflicting_new_points(selected_points, blue_points)
        if not selected_points:
            return
        green_points = [point for point in self._green_points.get(image_path, []) if not AnnotationEditorService.point_conflicts_with_any(point, selected_points)]
        blue_points.extend(selected_points)
        self._green_points[image_path] = AnnotationEditorService.dedupe_exact_points(green_points)
        self._blue_points[image_path] = AnnotationEditorService.dedupe_exact_points(blue_points)
        AnnotationMetadataService.save_metadata(
            image_path,
            processed=self._processed_flags.get(image_path, False),
            green_points=self._green_points[image_path],
            blue_points=self._blue_points[image_path],
        )
        self._rebuild_current_view()
        self.status_label.setText(f"Added {len(selected_points)} blue ignore points.")

    def _handle_line_draw(self, start_x: float, start_y: float, end_x: float, end_y: float, cursor_size: int) -> None:
        del cursor_size
        if self._current_image_path is None:
            return
        image_path = self._current_image_path
        new_green_points = AnnotationEditorService.build_line_green_points(start_x, start_y, end_x, end_y)
        if not new_green_points:
            return
        kept_green_points = [point for point in self._green_points.get(image_path, []) if not AnnotationEditorService.point_conflicts_with_any(point, new_green_points)]
        kept_blue_points = [point for point in self._blue_points.get(image_path, []) if not AnnotationEditorService.point_conflicts_with_any(point, new_green_points)]
        updated_green_points = list(kept_green_points)
        updated_green_points.extend(new_green_points)
        self._green_points[image_path] = AnnotationEditorService.dedupe_exact_points(updated_green_points)
        self._blue_points[image_path] = AnnotationEditorService.dedupe_exact_points(kept_blue_points)
        AnnotationMetadataService.save_metadata(
            image_path,
            processed=self._processed_flags.get(image_path, False),
            green_points=self._green_points[image_path],
            blue_points=self._blue_points[image_path],
        )
        self._rebuild_current_view()
        self.status_label.setText(f"Added {len(new_green_points)} green points along the drawn line.")

    def _save_and_next(self) -> None:
        if self._current_image_path is None:
            return
        image_path = self._current_image_path
        self._processed_flags[image_path] = True
        AnnotationMetadataService.save_metadata(
            image_path,
            processed=True,
            green_points=self._green_points.get(image_path, []),
            blue_points=self._blue_points.get(image_path, []),
        )
        row = self._image_paths.index(image_path)
        item = self.image_list.item(row)
        if item is not None:
            item.setText(self._list_item_text(image_path))
            item.setIcon(self._status_icon(image_path))
            item.setToolTip(self._build_tooltip(image_path))
        self._update_summary_label()
        self._rebuild_current_view()
        next_row = self._find_next_unannotated_row(row + 1)
        if next_row is not None:
            self.image_list.setCurrentRow(next_row)
            self.status_label.setText("Saved image and moved to the next pending image.")
        else:
            self.status_label.setText("Saved image. No pending images remain.")

    def _update_cursor_size(self) -> None:
        self.image_view.set_cursor_size(int(self.cursor_input.value()))

    def _update_line_mode(self, checked: bool) -> None:
        self.image_view.set_line_drawing_enabled(bool(checked))
        self._rebuild_current_view()

    def _load_cached_proposals(self, image_path: Path) -> CachedProposalData | None:
        if image_path not in self._proposal_cache:
            self._proposal_cache[image_path] = CachedProposalService.load(image_path)
        return self._proposal_cache[image_path]

    def _build_red_points(self, image_path: Path, visible_points: list[tuple[float, float, float]]) -> list[tuple[float, float]]:
        return [(item[0], item[1]) for item in self._build_red_visible_points(image_path, visible_points)]

    def _build_red_visible_points(self, image_path: Path, visible_points: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
        blocked_points = self._green_points.get(image_path, []) + self._blue_points.get(image_path, [])
        return [item for item in visible_points if not AnnotationEditorService.point_conflicts_with_any((item[0], item[1]), blocked_points)]

    def _build_tooltip(self, image_path: Path) -> str:
        proposals_ready = ProjectPaths.cnn_heatmap_path(image_path).exists() or ProjectPaths.unet_heatmap_path(image_path).exists()
        green_count = len(self._green_points.get(image_path, []))
        blue_count = len(self._blue_points.get(image_path, []))
        annotated = green_count > 0
        done = self._processed_flags.get(image_path, False)
        return "\n".join([image_path.name, f"Cached proposals: {'yes' if proposals_ready else 'no'}", f"Annotated: {'yes' if annotated else 'no'}", f"Done: {'yes' if done else 'no'}", f"Green points: {green_count}", f"Blue points: {blue_count}"])

    def _build_image_info_lines(self, image_path: Path, *, proposal_data: CachedProposalData | None, red_count: int) -> list[str]:
        lines = [f"Image: {image_path.name}"]
        if proposal_data is None:
            lines.extend(["Cached proposals: not available", f"Line drawing mode: {'on' if self.line_mode_checkbox.isChecked() else 'off'}"])
        else:
            lines.extend([f"Proposal source: {proposal_data.source_name}", "Cached proposals: ready", f"Candidate stride: {proposal_data.stride}px", f"Line drawing mode: {'on' if self.line_mode_checkbox.isChecked() else 'off'}", f"Visible red candidates: {red_count}", f"Max source score: {proposal_data.max_score * 100.0:.1f}%"])
        lines.extend([f"Annotated: {'yes' if self._green_points.get(image_path, []) else 'no'}", f"Marked done: {'yes' if self._processed_flags.get(image_path, False) else 'no'}", f"Green points: {len(self._green_points.get(image_path, []))}", f"Blue points: {len(self._blue_points.get(image_path, []))}"])
        return lines

    def _status_icon(self, image_path: Path) -> QIcon:
        proposals_ready = ProjectPaths.cnn_heatmap_path(image_path).exists() or ProjectPaths.unet_heatmap_path(image_path).exists()
        annotated = bool(self._green_points.get(image_path))
        done = self._processed_flags.get(image_path, False)
        has_any_labels = bool(self._green_points.get(image_path) or self._blue_points.get(image_path))
        if annotated:
            return self._annotated_icon
        if done or has_any_labels:
            return self._done_icon if done else self._draft_icon
        return self._ready_icon if proposals_ready else self._missing_icon

    @staticmethod
    def _short_name(image_path: Path) -> str:
        stem = image_path.stem
        if stem.startswith("rgb_"):
            stem = stem[4:]
        return stem[:8]

    def _list_item_text(self, image_path: Path) -> str:
        return self._short_name(image_path)

    def _refresh_list_items(self) -> None:
        for row, image_path in enumerate(self._image_paths):
            item = self.image_list.item(row)
            if item is None:
                continue
            item.setText(self._list_item_text(image_path))
            item.setIcon(self._status_icon(image_path))
            item.setToolTip(self._build_tooltip(image_path))

    @staticmethod
    def _build_status_icon(color: QColor) -> QIcon:
        pixmap = QPixmap(14, 14)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawEllipse(1, 1, 12, 12)
        painter.end()
        return QIcon(pixmap)

    def _update_summary_label(self) -> None:
        total_count = len(self._image_paths)
        annotated_count = sum(1 for image_path in self._image_paths if self._green_points.get(image_path))
        done_count = sum(1 for image_path in self._image_paths if self._processed_flags.get(image_path, False))
        skipped_count = sum(1 for image_path in self._image_paths if self._processed_flags.get(image_path, False) and not self._green_points.get(image_path))
        self.summary_label.setText(f"Annotated images: {annotated_count} / {total_count} | Done: {done_count} | Done without green: {skipped_count}")

    def _find_next_unannotated_row(self, start_row: int) -> int | None:
        if not self._image_paths:
            return None
        for row in range(start_row, len(self._image_paths)):
            image_path = self._image_paths[row]
            if not self._processed_flags.get(image_path, False):
                return row
        for row in range(0, min(start_row, len(self._image_paths))):
            image_path = self._image_paths[row]
            if not self._processed_flags.get(image_path, False):
                return row
        return None
