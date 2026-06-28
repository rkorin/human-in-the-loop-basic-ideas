from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QCloseEvent, QIcon, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import QApplication, QCheckBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QProgressDialog, QPushButton, QSplitter, QVBoxLayout, QWidget

from annotation_editor_service import AnnotationEditorService, MIN_LINE_LENGTH
from annotation_image_view import AnnotationImageView
from annotation_metadata_service import AnnotationMetadataService
from cached_proposals import CachedProposalData, CachedProposalService
from project_paths import ProjectPaths
from rgb_image_service import RgbImageService
from unet_settings_dialog import UnetSettingsDialog
from unet_training_service import UnetTrainingService


class _OperationCancelled(Exception):
    pass


class EditorWindow(QMainWindow):
    MAX_START_CANDIDATE_POINTS = 50
    MAX_CONTINUATION_CANDIDATE_POINTS = 2000
    MAX_VISIBLE_CANDIDATE_POINTS = 250
    CHAIN_CLOSE_SNAP_DISTANCE = 12.0
    OPEN_ENDPOINT_MATCH_DISTANCE = 18.0
    EDGE_START_DISTANCE = 32.0
    OPEN_POLYGON_START_BONUS = 0.25
    EDGE_START_BONUS = 0.15
    ANGLE_MATCH_TOLERANCE_DEGREES = 7.5
    MAX_BACKTRACK_ANGLE_FROM_REVERSE = 45.0

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Human-in-the-Loop Basic Ideas Editor")
        self.resize(1400, 900)
        self._image_paths: list[Path] = []
        self._current_image_path: Path | None = None
        self._proposal_cache: dict[Path, CachedProposalData | None] = {}
        self._proposal_cache_mtimes: dict[Path, float] = {}
        self._proposal_cache_model_versions: dict[Path, int] = {}
        self._continuation_suggestion_cache: dict[tuple, dict[str, object]] = {}
        self._lines: dict[Path, list[dict]] = {}
        self._ignore_points: dict[Path, list[dict]] = {}
        self._processed_flags: dict[Path, bool] = {}
        self._active_chain_point: tuple[float, float] | None = None
        self._hover_suggested_point: tuple[float, float] | None = None
        self._visible_points_with_scores: list[tuple[float, float, float]] = []
        self._suggested_points: list[tuple[float, float]] = []
        self._suggested_lines: list[dict] = []
        self._suggested_visible_lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self._selected_suggestion_index = 0
        self._default_point: tuple[float, float] | None = None
        self._secondary_point: tuple[float, float] | None = None
        self._highlight_line: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._cancel_long_operation = False
        self._busy_dialog: QProgressDialog | None = None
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
        title = QLabel("Line Annotation Editor")
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        toolbar.addWidget(title)
        toolbar.addStretch(1)
        toolbar.addWidget(QLabel(f"Max red points: {self.MAX_VISIBLE_CANDIDATE_POINTS}"))
        self.line_mode_checkbox = QCheckBox("Line drawing mode")
        self.line_mode_checkbox.setChecked(True)
        self.line_mode_checkbox.toggled.connect(self._update_line_mode)
        toolbar.addWidget(self.line_mode_checkbox)
        self.unet_button = QPushButton("U-Net settings")
        self.unet_button.clicked.connect(self._open_unet_settings)
        toolbar.addWidget(self.unet_button)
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
        self.info_label = QLabel("No image selected.")
        self.info_label.setWordWrap(True)
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.info_label.setMinimumHeight(220)
        self.info_label.setStyleSheet("padding: 8px; background: #11161c; border: 1px solid #2a3440;")
        left_layout.addWidget(self.info_label, 1)
        splitter.addWidget(left_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        self.image_view = AnnotationImageView()
        self.image_view.leftActionRequested.connect(self._handle_left_click)
        self.image_view.rightActionRequested.connect(self._handle_right_click)
        self.image_view.hoverPointChanged.connect(self._handle_hover_point)
        self.image_view.acceptSuggestionRequested.connect(self._accept_suggestion)
        self.image_view.cancelChainRequested.connect(self._cancel_chain)
        self.image_view.cycleSuggestionRequested.connect(self._cycle_suggestion)
        self.image_view.set_line_drawing_enabled(True)
        right_layout.addWidget(self.image_view, 1)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([320, 1120])
        root.addWidget(splitter, 1)

        self._save_shortcut = QShortcut(QKeySequence("X"), self)
        self._save_shortcut.activated.connect(self._save_and_next)
        self._space_shortcut = QShortcut(QKeySequence("Space"), self)
        self._space_shortcut.activated.connect(lambda: self._accept_suggestion(False))
        self._ctrl_space_shortcut = QShortcut(QKeySequence("Ctrl+Space"), self)
        self._ctrl_space_shortcut.activated.connect(lambda: self._accept_suggestion(True))
        self._reload_all()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._cancel_long_operation = True
        if self._busy_dialog is not None:
            self._busy_dialog.cancel()
        event.accept()
        super().closeEvent(event)

    def _reload_all(self) -> None:
        selected_image = self._current_image_path
        self._image_paths = ProjectPaths.rgb_tif_files()
        self._proposal_cache = {path: data for path, data in self._proposal_cache.items() if path in self._image_paths}
        self._proposal_cache_mtimes = {path: mtime for path, mtime in self._proposal_cache_mtimes.items() if path in self._image_paths}
        self._proposal_cache_model_versions = {path: version for path, version in self._proposal_cache_model_versions.items() if path in self._image_paths}
        self._continuation_suggestion_cache = {}
        self._lines = {}
        self._ignore_points = {}
        self._processed_flags = {}
        self.image_list.clear()
        for image_path in self._image_paths:
            lines, ignore_points = AnnotationMetadataService.load_annotation(image_path)
            processed = AnnotationMetadataService.is_processed(image_path)
            self._lines[image_path] = lines
            self._ignore_points[image_path] = ignore_points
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
            target_row = self._image_paths.index(selected_image)
        else:
            next_row = self._find_next_unannotated_row(0)
            target_row = next_row if next_row is not None else 0
        self.image_list.setCurrentRow(target_row)
        if 0 <= target_row < len(self._image_paths):
            self._current_image_path = self._image_paths[target_row]
            self._rebuild_current_view()

    def _on_row_changed(self, row: int) -> None:
        self._active_chain_point = None
        self._hover_suggested_point = None
        if row < 0 or row >= len(self._image_paths):
            self._current_image_path = None
            self.image_view.clear()
            self.info_label.setText("No image selected.")
            return
        self._current_image_path = self._image_paths[row]
        self._rebuild_current_view()

    def _rebuild_current_view(self) -> None:
        self._suggested_points = []
        self._suggested_lines = []
        self._suggested_visible_lines = []
        self._default_point = None
        self._secondary_point = None
        self._highlight_line = None
        self._visible_points_with_scores = []
        if self._current_image_path is None:
            return
        image_path = self._current_image_path
        proposal_data = self._ensure_cached_proposals(image_path)
        lines = self._lines.get(image_path, [])
        ignore_points = self._ignore_points.get(image_path, [])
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
            self._refresh_annotations_only(proposal_data=None, candidate_count=0)
            if UnetTrainingService.model_exists():
                self.status_label.setText("Line editor ready. Cache is unavailable for this image.")
            else:
                self.status_label.setText("Line editor ready. Train a U-Net model to enable cached suggestions.")
            return
        visible_points = CachedProposalService.build_visible_points(proposal_data, self.MAX_VISIBLE_CANDIDATE_POINTS)
        self._visible_points_with_scores = self._build_visible_points_with_scores(image_path, visible_points)
        candidate_points = [(item[0], item[1]) for item in self._visible_points_with_scores]
        self._recompute_suggestions(lines, proposal_data)
        overlay = np.zeros((proposal_data.image_rgb.shape[0], proposal_data.image_rgb.shape[1], 4), dtype=np.uint8)
        self.image_view.set_content(proposal_data.image_rgb, overlay)
        self._refresh_annotations_only(proposal_data=proposal_data, candidate_count=len(candidate_points))
        self.status_label.setText(self._suggestion_status_text())

    def _handle_left_click(self, x_pos: float, y_pos: float, cursor_size: int, ctrl_pressed: bool) -> None:
        if self._current_image_path is None:
            return
        if not self.line_mode_checkbox.isChecked():
            self.status_label.setText("Line drawing mode is disabled.")
            return
        selected_point = None
        if not ctrl_pressed:
            selected_point = AnnotationEditorService.nearest_point_in_cursor(
                self._suggested_points,
                x_pos,
                y_pos,
                cursor_size,
            )
        if selected_point is None:
            selected_point = (float(x_pos), float(y_pos))
        self._accept_point(
            selected_point,
            manual=ctrl_pressed or selected_point not in self._suggested_points,
            ctrl_override=ctrl_pressed,
        )

    def _handle_right_click(self, x_pos: float, y_pos: float, cursor_size: int, ignore_mode: bool) -> None:
        if self._current_image_path is None:
            return
        image_path = self._current_image_path
        if ignore_mode:
            ignore_points = list(self._ignore_points.get(image_path, []))
            new_ignore_points = AnnotationEditorService.build_ignore_points_for_cursor(
                x_pos,
                y_pos,
                cursor_size,
                ignore_points,
            )
            if not new_ignore_points:
                self.status_label.setText("Ignore area already contains blue points.")
                return
            ignore_points.extend(new_ignore_points)
            self._ignore_points[image_path] = ignore_points
            self._save_current_annotation()
            self._rebuild_current_view()
            self.status_label.setText(f"Added {len(new_ignore_points)} blue ignore point(s).")
            return
        if self._active_chain_point is not None:
            self._cancel_chain()
            return
        line_index = AnnotationEditorService.find_line_index_near_point(
            self._lines.get(image_path, []),
            x_pos,
            y_pos,
            max_distance=max(1.0, float(cursor_size) / 2.0),
        )
        if line_index is None:
            self.status_label.setText("No saved line was close enough to delete.")
            return
        lines = list(self._lines.get(image_path, []))
        lines.pop(line_index)
        self._lines[image_path] = lines
        self._save_current_annotation()
        self._rebuild_current_view()
        self.status_label.setText("Deleted one line.")

    def _handle_hover_point(self, x_pos: float, y_pos: float) -> None:
        if x_pos < 0 or y_pos < 0:
            if self._hover_suggested_point is not None:
                self._hover_suggested_point = None
                self._refresh_annotations_only()
            return
        hovered = AnnotationEditorService.nearest_point_in_cursor(
            self._suggested_points,
            x_pos,
            y_pos,
            12,
        )
        if hovered == self._hover_suggested_point:
            return
        self._hover_suggested_point = hovered
        self._refresh_annotations_only()

    def _accept_suggestion(self, use_secondary: bool) -> None:
        selected_point = self._secondary_point if use_secondary else self._default_point
        if selected_point is None:
            self.status_label.setText("No suggested point is available to accept.")
            return
        self._accept_point(selected_point, manual=False, ctrl_override=use_secondary)

    def _accept_point(self, point: tuple[float, float], *, manual: bool, ctrl_override: bool) -> None:
        if self._current_image_path is None:
            return
        image_path = self._current_image_path
        if self._active_chain_point is None:
            self._active_chain_point = point
            self._rebuild_current_view()
            prefix = "Started chain from manual point." if manual else "Accepted suggested start point."
            self.status_label.setText(prefix)
            return
        lines = list(self._lines.get(image_path, []))
        snapped_point = self._snap_point_to_existing_endpoint(
            point,
            lines,
            exclude_point=self._active_chain_point,
        )
        accepted_point = snapped_point if snapped_point is not None else point
        if AnnotationEditorService.line_length(self._active_chain_point, accepted_point) < MIN_LINE_LENGTH:
            self.status_label.setText("Candidate line is shorter than the 24 px minimum.")
            return
        if self._is_forbidden_backward_turn(self._active_chain_point, accepted_point, lines):
            self.status_label.setText("Backward turns sharper than 45 degrees are not allowed.")
            return
        new_pair_key = AnnotationEditorService.normalized_pair_key(self._active_chain_point, accepted_point)
        existing_pair_keys = {
            AnnotationEditorService.normalized_pair_key(
                (float(line["start"]["x"]), float(line["start"]["y"])),
                (float(line["end"]["x"]), float(line["end"]["y"])),
            )
            for line in lines
        }
        if new_pair_key in existing_pair_keys:
            self.status_label.setText("That line already exists.")
            return
        conflicts = AnnotationEditorService.conflicting_line_indices(self._active_chain_point, accepted_point, lines)
        if conflicts and not ctrl_override:
            self.status_label.setText("Suggested line would intersect an accepted line.")
            return
        if conflicts and ctrl_override:
            lines = [line for index, line in enumerate(lines) if index not in set(conflicts)]
        lines.append(
            AnnotationEditorService.make_line(
                self._active_chain_point[0],
                self._active_chain_point[1],
                accepted_point[0],
                accepted_point[1],
            )
        )
        self._lines[image_path] = lines
        closed_chain = snapped_point is not None
        self._active_chain_point = None if closed_chain else accepted_point
        self._save_current_annotation()
        self._rebuild_current_view()
        if conflicts and ctrl_override:
            prefix = f"Accepted Ctrl override and removed {len(conflicts)} conflicting line(s)."
        elif closed_chain:
            prefix = "Closed polygon by snapping to an existing point."
        else:
            prefix = "Added line to manual point." if manual else "Accepted suggested continuation."
        self.status_label.setText(prefix)

    def _cancel_chain(self) -> None:
        self._active_chain_point = None
        self._rebuild_current_view()
        self.status_label.setText("Finished current drawing chain.")

    def _save_and_next(self) -> None:
        if self._current_image_path is None:
            return
        image_path = self._current_image_path
        self._processed_flags[image_path] = True
        self._save_current_annotation()
        self._active_chain_point = None
        row = self._image_paths.index(image_path)
        next_row = self._find_next_unannotated_row(row + 1)
        if next_row is not None:
            self.image_list.setCurrentRow(next_row)
            self.status_label.setText("Saved image and moved to the next pending image.")
        else:
            self._rebuild_current_view()
            self.status_label.setText("Saved image. No pending images remain.")

    def _update_line_mode(self, checked: bool) -> None:
        self.image_view.set_line_drawing_enabled(bool(checked))
        if not checked:
            self._active_chain_point = None
        self._rebuild_current_view()

    def _open_unet_settings(self) -> None:
        dialog = UnetSettingsDialog(parent=self)
        dialog.exec()
        self._proposal_cache = {}
        self._proposal_cache_mtimes = {}
        self._proposal_cache_model_versions = {}
        self._continuation_suggestion_cache = {}
        self._refresh_list_items()
        self._rebuild_current_view()
        self.status_label.setText("U-Net settings updated.")

    def _load_cached_proposals(self, image_path: Path) -> CachedProposalData | None:
        if image_path not in self._proposal_cache:
            self._proposal_cache[image_path] = CachedProposalService.load(image_path)
            cache_path = ProjectPaths.proposal_cache_path(image_path)
            self._proposal_cache_mtimes[image_path] = cache_path.stat().st_mtime if cache_path.exists() else 0.0
            cached_entry = self._proposal_cache[image_path]
            self._proposal_cache_model_versions[image_path] = 0 if cached_entry is None else int(cached_entry.model_version)
        return self._proposal_cache[image_path]

    def _ensure_cached_proposals(self, image_path: Path) -> CachedProposalData | None:
        cache_path = ProjectPaths.proposal_cache_path(image_path)
        current_model_version = UnetTrainingService.model_version()
        cached_data = self._load_cached_proposals(image_path)
        cache_exists = cache_path.exists()
        cache_model_version = self._proposal_cache_model_versions.get(image_path, 0)
        disk_mtime = cache_path.stat().st_mtime if cache_exists else 0.0
        memory_mtime = self._proposal_cache_mtimes.get(image_path, 0.0)

        if cache_exists and disk_mtime > memory_mtime:
            self._proposal_cache.pop(image_path, None)
            self._proposal_cache_mtimes.pop(image_path, None)
            self._proposal_cache_model_versions.pop(image_path, None)
            cached_data = self._load_cached_proposals(image_path)
            cache_model_version = self._proposal_cache_model_versions.get(image_path, 0)

        cache_is_stale = (
            UnetTrainingService.model_exists()
            and (
                not cache_exists
                or cached_data is None
                or cached_data.cache_version < UnetTrainingService.proposal_cache_version()
                or cache_model_version <= 0
                or cache_model_version < current_model_version
            )
        )
        if cache_is_stale:
            if cache_path.exists():
                cache_path.unlink()
            self._proposal_cache.pop(image_path, None)
            self._proposal_cache_mtimes.pop(image_path, None)
            self._proposal_cache_model_versions.pop(image_path, None)
            self._build_cache_with_progress(image_path, is_update=cache_exists)
            cached_data = self._load_cached_proposals(image_path)
        return cached_data

    def _build_cache_with_progress(self, image_path: Path, *, is_update: bool) -> None:
        action_label = "Updating" if is_update else "Creating"
        progress_dialog = QProgressDialog(f"{action_label} proposal cache for {image_path.name}...", "Cancel", 0, 0, self)
        progress_dialog.setWindowTitle("Building Proposal Cache")
        progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        progress_dialog.setMinimumDuration(0)
        progress_dialog.setValue(0)
        progress_dialog.setAutoClose(False)
        progress_dialog.setAutoReset(False)
        self._cancel_long_operation = False
        self._busy_dialog = progress_dialog

        def on_progress(current: int, total: int, text: str) -> None:
            progress_dialog.setMaximum(max(1, total))
            progress_dialog.setValue(max(0, min(current, total)))
            progress_dialog.setLabelText(text)
            self.status_label.setText(text)
            QApplication.processEvents()
            self._raise_if_cancelled(progress_dialog)

        def on_detail(text: str) -> None:
            progress_dialog.setLabelText(text)
            self.status_label.setText(text)
            QApplication.processEvents()
            self._raise_if_cancelled(progress_dialog)

        progress_dialog.show()
        QApplication.processEvents()
        try:
            UnetTrainingService.build_and_save_proposal_cache_with_progress(
                image_path,
                progress_callback=on_progress,
                detail_callback=on_detail,
            )
            self._refresh_list_items()
        except _OperationCancelled:
            self.status_label.setText("Cache build cancelled.")
        except Exception as ex:
            self.status_label.setText(f"Failed to build cache: {ex}")
        finally:
            self._busy_dialog = None
            progress_dialog.close()
            self._cancel_long_operation = False

    def _build_visible_points_with_scores(
        self,
        image_path: Path,
        visible_points: list[tuple[float, float, float]],
    ) -> list[tuple[float, float, float]]:
        blocked_points = AnnotationEditorService.line_points(self._lines.get(image_path, [])) + AnnotationEditorService.ignore_positions(self._ignore_points.get(image_path, []))
        return [
            item
            for item in visible_points
            if not AnnotationEditorService.point_conflicts_with_any((item[0], item[1]), blocked_points)
        ]

    def _refresh_annotations_only(
        self,
        *,
        proposal_data: CachedProposalData | None | object = ...,
        candidate_count: int | None = None,
    ) -> None:
        if self._current_image_path is None:
            return
        image_path = self._current_image_path
        if proposal_data is ...:
            proposal_data = self._load_cached_proposals(image_path)
        lines = self._lines.get(image_path, [])
        ignore_points = self._ignore_points.get(image_path, [])
        candidate_points = [(item[0], item[1]) for item in self._visible_points_with_scores]
        self.image_view.set_active_chain_point(self._active_chain_point)
        self.image_view.set_annotations(
            candidate_points,
            lines,
            ignore_points,
            suggested_lines=self._suggested_visible_lines,
            highlight_line=self._highlight_line,
            default_point=self._default_point,
            secondary_point=self._secondary_point,
            hover_suggested_point=self._hover_suggested_point,
        )
        if candidate_count is None:
            candidate_count = len(candidate_points)
        self.info_label.setText("\n".join(self._build_image_info_lines(image_path, proposal_data=proposal_data if isinstance(proposal_data, CachedProposalData) else None, red_count=candidate_count)))

    def _recompute_suggestions(self, existing_lines: list[dict], proposal_data: CachedProposalData) -> None:
        candidate_points = [(item[0], item[1]) for item in self._visible_points_with_scores]
        continuation_candidate_points = self._continuation_candidate_points(proposal_data)
        open_polygon_endpoints = self._open_polygon_endpoints(existing_lines)
        primary_search_points = self._primary_search_points(candidate_points, open_polygon_endpoints)
        if len(candidate_points) < 2 and len(primary_search_points) < 2:
            return
        existing_pair_keys = {
            AnnotationEditorService.normalized_pair_key(
                (float(line["start"]["x"]), float(line["start"]["y"])),
                (float(line["end"]["x"]), float(line["end"]["y"])),
            )
            for line in existing_lines
        }
        ranking: list[dict] = []
        cache: dict[tuple[tuple[int, int], tuple[int, int]], dict] = {}
        probability_map = proposal_data.probability_map
        score_lookup = AnnotationEditorService.build_score_lookup(self._visible_points_with_scores)
        segment_score_cache: dict[tuple[tuple[float, float], tuple[float, float]], float] = {}
        if self._active_chain_point is None:
            start_points = list(primary_search_points)
            end_points = list(primary_search_points)
            seen_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
            for start in start_points:
                for end in end_points:
                    if AnnotationEditorService.point_key(start) == AnnotationEditorService.point_key(end):
                        continue
                    if AnnotationEditorService.line_length(start, end) < MIN_LINE_LENGTH:
                        continue
                    key = AnnotationEditorService.normalized_pair_key(start, end)
                    if key in seen_pairs:
                        continue
                    if key in existing_pair_keys:
                        continue
                    if AnnotationEditorService.line_intersects_existing(start, end, existing_lines):
                        continue
                    seen_pairs.add(key)
                    record = cache.get(key)
                    if record is None:
                        record = (
                            AnnotationEditorService.map_line_weight_record(start, end, probability_map, segment_score_cache)
                            if probability_map is not None
                            else AnnotationEditorService.line_weight_record(start, end, score_lookup, segment_score_cache)
                        )
                        cache[key] = record
                    ranking.append({"start": start, "end": end, **record})
            for item in ranking:
                self._apply_primary_start_bias(
                    item,
                    existing_lines,
                    image_height=proposal_data.image_rgb.shape[0],
                    image_width=proposal_data.image_rgb.shape[1],
                    open_polygon_endpoints=open_polygon_endpoints,
                )
        else:
            cache_key = self._continuation_cache_key(existing_lines, continuation_candidate_points)
            cached_payload = self._continuation_suggestion_cache.get(cache_key)
            if cached_payload is not None:
                ranking = [dict(item) for item in cached_payload.get("ranking", [])]
            else:
                progress_dialog = QProgressDialog("Searching pair...", "Cancel", 0, max(1, len(continuation_candidate_points)), self)
                progress_dialog.setWindowTitle("Searching Pair")
                progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
                progress_dialog.setMinimumDuration(0)
                progress_dialog.setValue(0)
                progress_dialog.setAutoClose(False)
                progress_dialog.setAutoReset(False)
                self._cancel_long_operation = False
                self._busy_dialog = progress_dialog
                progress_dialog.show()
                QApplication.processEvents()
                try:
                    for index, end in enumerate(continuation_candidate_points, start=1):
                        progress_dialog.setValue(index)
                        progress_dialog.setLabelText(f"Searching pair... {index}/{len(continuation_candidate_points)}")
                        self.status_label.setText(f"Searching pair... {index}/{len(continuation_candidate_points)}")
                        QApplication.processEvents()
                        self._raise_if_cancelled(progress_dialog)
                        if AnnotationEditorService.point_key(end) == AnnotationEditorService.point_key(self._active_chain_point):
                            continue
                        if AnnotationEditorService.line_length(self._active_chain_point, end) < MIN_LINE_LENGTH:
                            continue
                        key = AnnotationEditorService.normalized_pair_key(self._active_chain_point, end)
                        if key in existing_pair_keys:
                            continue
                        if AnnotationEditorService.line_intersects_existing(self._active_chain_point, end, existing_lines):
                            continue
                        if self._is_forbidden_backward_turn(self._active_chain_point, end, existing_lines):
                            continue
                        record = cache.get(key)
                        if record is None:
                            record = (
                                AnnotationEditorService.map_line_weight_record(self._active_chain_point, end, probability_map, segment_score_cache)
                                if probability_map is not None
                                else AnnotationEditorService.line_weight_record(self._active_chain_point, end, score_lookup, segment_score_cache)
                            )
                            cache[key] = record
                        ranked_record = dict(record)
                        self._apply_continuation_angle_bias(ranked_record, self._active_chain_point, end, existing_lines)
                        ranking.append({"start": self._active_chain_point, "end": end, **ranked_record})
                except _OperationCancelled:
                    self.status_label.setText("Pair search cancelled.")
                    return
                finally:
                    self._busy_dialog = None
                    progress_dialog.close()
                    self._cancel_long_operation = False
                self._continuation_suggestion_cache[cache_key] = {"ranking": [dict(item) for item in ranking]}
        if not ranking:
            return
        top_density = sorted(ranking, key=lambda item: (-item["weightPerPixel"], -item["totalWeight"]))[:5]
        self._suggested_visible_lines = []
        self._suggested_lines = [dict(item) for item in top_density]
        if self._selected_suggestion_index >= len(self._suggested_lines):
            self._selected_suggestion_index = 0
        if self._active_chain_point is None:
            champion_density_line = top_density[0] if top_density else None
            unique_points: list[tuple[float, float]] = []
            priority_points: list[tuple[float, float]] = []
            if champion_density_line is not None:
                priority_points.append(
                    self._preferred_primary_start_point_for_line(
                        champion_density_line,
                        score_lookup,
                        image_height=proposal_data.image_rgb.shape[0],
                        image_width=proposal_data.image_rgb.shape[1],
                        open_polygon_endpoints=open_polygon_endpoints,
                    )
                )
            for point in priority_points:
                if any(AnnotationEditorService.point_key(point) == AnnotationEditorService.point_key(existing) for existing in unique_points):
                    continue
                unique_points.append(point)
            for item in self._suggested_lines:
                for point in (item["start"], item["end"]):
                    if any(AnnotationEditorService.point_key(point) == AnnotationEditorService.point_key(existing) for existing in unique_points):
                        continue
                    unique_points.append(point)
            self._suggested_points = unique_points
        else:
            ranked_points = [item["end"] for item in self._suggested_lines]
            unique_points = []
            for point in ranked_points:
                if any(AnnotationEditorService.point_key(point) == AnnotationEditorService.point_key(existing) for existing in unique_points):
                    continue
                unique_points.append(point)
            self._suggested_points = unique_points
        self._sync_selected_suggestion()

    def _raise_if_cancelled(self, progress_dialog: QProgressDialog) -> None:
        if self._cancel_long_operation or progress_dialog.wasCanceled() or not self.isVisible():
            raise _OperationCancelled()

    def _sync_selected_suggestion(self) -> None:
        if not self._suggested_points:
            self._default_point = None
            self._secondary_point = None
            self._highlight_line = None
            self._selected_suggestion_index = 0
            return
        self._selected_suggestion_index = max(0, min(self._selected_suggestion_index, len(self._suggested_points) - 1))
        self._default_point = self._suggested_points[self._selected_suggestion_index]
        secondary_index = self._selected_suggestion_index + 1
        self._secondary_point = self._suggested_points[secondary_index] if secondary_index < len(self._suggested_points) else None
        self._highlight_line = None
        for line in self._suggested_lines:
            if self._active_chain_point is None:
                if (
                    AnnotationEditorService.point_key(line["start"]) == AnnotationEditorService.point_key(self._default_point)
                    or AnnotationEditorService.point_key(line["end"]) == AnnotationEditorService.point_key(self._default_point)
                ):
                    self._highlight_line = (line["start"], line["end"])
                    break
            else:
                if AnnotationEditorService.point_key(line["end"]) == AnnotationEditorService.point_key(self._default_point):
                    self._highlight_line = (line["start"], line["end"])
                    break
        if self._highlight_line is None and self._suggested_lines:
            self._highlight_line = (self._suggested_lines[0]["start"], self._suggested_lines[0]["end"])

    @staticmethod
    def _strongest_endpoint_for_line(line: dict, score_lookup: dict[tuple[int, int], float]) -> tuple[float, float]:
        start = line["start"]
        end = line["end"]
        start_score = AnnotationEditorService.lookup_score(score_lookup, start)
        end_score = AnnotationEditorService.lookup_score(score_lookup, end)
        if end_score > start_score:
            return end
        if start_score > end_score:
            return start
        start_key = AnnotationEditorService.point_key(start)
        end_key = AnnotationEditorService.point_key(end)
        return start if start_key <= end_key else end

    def _preferred_primary_start_point_for_line(
        self,
        line: dict,
        score_lookup: dict[tuple[int, int], float],
        *,
        image_height: int,
        image_width: int,
        open_polygon_endpoints: list[tuple[float, float]],
    ) -> tuple[float, float]:
        open_endpoint = self._matching_open_polygon_endpoint(line, open_polygon_endpoints)
        if open_endpoint is not None:
            return open_endpoint
        edge_endpoint = self._edge_endpoint_for_line(line, image_height=image_height, image_width=image_width)
        if edge_endpoint is not None:
            return edge_endpoint
        return self._strongest_endpoint_for_line(line, score_lookup)

    def _snap_point_to_existing_endpoint(
        self,
        point: tuple[float, float],
        existing_lines: list[dict],
        *,
        exclude_point: tuple[float, float] | None = None,
    ) -> tuple[float, float] | None:
        best_point: tuple[float, float] | None = None
        best_distance = self.CHAIN_CLOSE_SNAP_DISTANCE
        exclude_key = None if exclude_point is None else AnnotationEditorService.point_key(exclude_point)
        for endpoint in AnnotationEditorService.line_endpoints(existing_lines):
            if exclude_key is not None and AnnotationEditorService.point_key(endpoint) == exclude_key:
                continue
            distance = AnnotationEditorService.line_length(point, endpoint)
            if distance <= best_distance:
                best_distance = distance
                best_point = endpoint
        return best_point

    def _apply_continuation_angle_bias(
        self,
        record: dict,
        start: tuple[float, float],
        end: tuple[float, float],
        existing_lines: list[dict],
    ) -> None:
        total_bonus = 0.0
        closing_point = self._snap_point_to_existing_endpoint(
            end,
            existing_lines,
            exclude_point=start,
        )
        if closing_point is not None:
            total_bonus += 0.15
            record["closingBonus"] = 0.15

        angle = self._continuation_turn_angle(start, end, existing_lines)
        angle_bonus = 0.0
        if angle is not None:
            if self._angle_matches(angle, 0.0):
                angle_bonus = 0.15
            elif self._angle_matches(angle, 90.0):
                angle_bonus = 0.25
            elif self._angle_matches_any(angle, (30.0, 45.0, 60.0)):
                angle_bonus = 0.05
        total_bonus += angle_bonus
        if total_bonus <= 0.0:
            return

        record["totalWeight"] = float(record["totalWeight"]) * (1.0 + total_bonus)
        record["weightPerPixel"] = float(record["weightPerPixel"]) * (1.0 + total_bonus)
        record["angleBonus"] = angle_bonus
        record["totalBonus"] = total_bonus
        if angle is not None:
            record["turnAngle"] = angle

    def _apply_primary_start_bias(
        self,
        record: dict,
        existing_lines: list[dict],
        *,
        image_height: int,
        image_width: int,
        open_polygon_endpoints: list[tuple[float, float]],
    ) -> None:
        del existing_lines
        total_bonus = 0.0
        open_endpoint = self._matching_open_polygon_endpoint(record, open_polygon_endpoints)
        if open_endpoint is not None:
            total_bonus += self.OPEN_POLYGON_START_BONUS
            record["openPolygonBonus"] = self.OPEN_POLYGON_START_BONUS
            record["openPolygonStartPoint"] = open_endpoint
        edge_endpoint = self._edge_endpoint_for_line(record, image_height=image_height, image_width=image_width)
        if edge_endpoint is not None:
            total_bonus += self.EDGE_START_BONUS
            record["edgeStartBonus"] = self.EDGE_START_BONUS
            record["edgeStartPoint"] = edge_endpoint
        if total_bonus <= 0.0:
            return
        record["totalWeight"] = float(record["totalWeight"]) * (1.0 + total_bonus)
        record["weightPerPixel"] = float(record["weightPerPixel"]) * (1.0 + total_bonus)
        record["primaryTotalBonus"] = total_bonus

    def _open_polygon_endpoints(self, existing_lines: list[dict]) -> list[tuple[float, float]]:
        endpoint_groups: list[dict[str, object]] = []
        for endpoint in AnnotationEditorService.line_endpoints(existing_lines):
            matched_group: dict[str, object] | None = None
            best_distance = self.OPEN_ENDPOINT_MATCH_DISTANCE
            for group in endpoint_groups:
                anchor = group["anchor"]
                assert isinstance(anchor, tuple)
                distance = AnnotationEditorService.line_length(endpoint, anchor)
                if distance <= best_distance:
                    best_distance = distance
                    matched_group = group
            if matched_group is None:
                endpoint_groups.append({"anchor": endpoint, "count": 1})
            else:
                matched_group["count"] = int(matched_group["count"]) + 1
        return [
            group["anchor"]
            for group in endpoint_groups
            if int(group["count"]) == 1
        ]

    def _primary_search_points(
        self,
        candidate_points: list[tuple[float, float]],
        open_polygon_endpoints: list[tuple[float, float]],
    ) -> list[tuple[float, float]]:
        combined_points: list[tuple[float, float]] = []
        for point in open_polygon_endpoints:
            if any(AnnotationEditorService.point_conflicts_with_any(point, [existing]) for existing in combined_points):
                continue
            combined_points.append(point)
        for point in candidate_points[:min(self.MAX_START_CANDIDATE_POINTS, len(candidate_points))]:
            if AnnotationEditorService.point_conflicts_with_any(point, combined_points):
                continue
            combined_points.append(point)
        return combined_points

    def _matching_open_polygon_endpoint(
        self,
        line: dict,
        open_polygon_endpoints: list[tuple[float, float]],
    ) -> tuple[float, float] | None:
        best_point: tuple[float, float] | None = None
        best_distance = self.OPEN_ENDPOINT_MATCH_DISTANCE
        for endpoint in open_polygon_endpoints:
            for point in (line["start"], line["end"]):
                distance = AnnotationEditorService.line_length(endpoint, point)
                if distance <= best_distance:
                    best_distance = distance
                    best_point = endpoint
        return best_point

    def _edge_endpoint_for_line(
        self,
        line: dict,
        *,
        image_height: int,
        image_width: int,
    ) -> tuple[float, float] | None:
        best_point: tuple[float, float] | None = None
        best_distance = self.EDGE_START_DISTANCE
        for point in (line["start"], line["end"]):
            distance = self._distance_to_image_edge(point, image_height=image_height, image_width=image_width)
            if distance <= best_distance:
                best_distance = distance
                best_point = point
        return best_point

    @staticmethod
    def _distance_to_image_edge(
        point: tuple[float, float],
        *,
        image_height: int,
        image_width: int,
    ) -> float:
        max_x = max(0.0, float(image_width) - 1.0)
        max_y = max(0.0, float(image_height) - 1.0)
        return min(
            float(point[0]),
            float(point[1]),
            max(0.0, max_x - float(point[0])),
            max(0.0, max_y - float(point[1])),
        )

    @staticmethod
    def _find_previous_segment_for_active_point(
        existing_lines: list[dict],
        active_point: tuple[float, float],
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        active_key = AnnotationEditorService.point_key(active_point)
        for line in reversed(existing_lines):
            start = (float(line["start"]["x"]), float(line["start"]["y"]))
            end = (float(line["end"]["x"]), float(line["end"]["y"]))
            if AnnotationEditorService.point_key(end) == active_key:
                return (start, end)
            if AnnotationEditorService.point_key(start) == active_key:
                return (end, start)
        return None

    def _continuation_turn_angle(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        existing_lines: list[dict],
    ) -> float | None:
        previous_segment = self._find_previous_segment_for_active_point(existing_lines, start)
        if previous_segment is None:
            return None
        previous_start, previous_end = previous_segment
        previous_vector = (previous_end[0] - previous_start[0], previous_end[1] - previous_start[1])
        next_vector = (end[0] - start[0], end[1] - start[1])
        previous_length = math.hypot(previous_vector[0], previous_vector[1])
        next_length = math.hypot(next_vector[0], next_vector[1])
        if previous_length <= 1e-6 or next_length <= 1e-6:
            return None
        dot = previous_vector[0] * next_vector[0] + previous_vector[1] * next_vector[1]
        cosine = max(-1.0, min(1.0, dot / (previous_length * next_length)))
        return math.degrees(math.acos(cosine))

    def _is_forbidden_backward_turn(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        existing_lines: list[dict],
    ) -> bool:
        angle = self._continuation_turn_angle(start, end, existing_lines)
        if angle is None:
            return False
        return angle >= (180.0 - self.MAX_BACKTRACK_ANGLE_FROM_REVERSE)

    def _angle_matches(self, angle: float, target: float) -> bool:
        return abs(float(angle) - float(target)) <= self.ANGLE_MATCH_TOLERANCE_DEGREES

    def _angle_matches_any(self, angle: float, targets: tuple[float, ...]) -> bool:
        return any(self._angle_matches(angle, target) for target in targets)

    def _cycle_suggestion(self, delta: int) -> None:
        if not self._suggested_points:
            return
        self._selected_suggestion_index = (self._selected_suggestion_index + int(delta)) % len(self._suggested_points)
        self._sync_selected_suggestion()
        self._refresh_annotations_only()

    def _continuation_cache_key(
        self,
        existing_lines: list[dict],
        candidate_points: list[tuple[float, float]],
    ) -> tuple:
        image_key = "" if self._current_image_path is None else str(self._current_image_path)
        active_key = None if self._active_chain_point is None else AnnotationEditorService.point_key(self._active_chain_point)
        candidate_keys = tuple(AnnotationEditorService.point_key(point) for point in candidate_points)
        line_keys = tuple(
            sorted(
                (
                    AnnotationEditorService.normalized_pair_key(
                        (float(line["start"]["x"]), float(line["start"]["y"])),
                        (float(line["end"]["x"]), float(line["end"]["y"])),
                    )
                    for line in existing_lines
                ),
                key=lambda item: (item[0][1], item[0][0], item[1][1], item[1][0]),
            )
        )
        return (image_key, active_key, candidate_keys, line_keys, self.MAX_VISIBLE_CANDIDATE_POINTS)

    def _continuation_candidate_points(self, proposal_data: CachedProposalData) -> list[tuple[float, float]]:
        if self._current_image_path is None:
            return []
        blocked_points = AnnotationEditorService.line_points(self._lines.get(self._current_image_path, [])) + AnnotationEditorService.ignore_positions(self._ignore_points.get(self._current_image_path, []))
        candidate_points: list[tuple[float, float]] = []
        for point_x, point_y in proposal_data.candidate_points[:self.MAX_CONTINUATION_CANDIDATE_POINTS]:
            point = (float(point_x), float(point_y))
            if AnnotationEditorService.point_conflicts_with_any(point, blocked_points):
                continue
            candidate_points.append(point)
        return candidate_points

    def _suggestion_status_text(self) -> str:
        if self._active_chain_point is None:
            if self._default_point is None:
                return "Line editor ready. Draw chains with left click."
            return "Line editor ready. Space accepts current suggestion, Ctrl+Space accepts the next one, Tab cycles suggestions."
        if self._default_point is None:
            return "Chain active. Left click places the next point manually, right click finishes the chain."
        return "Chain active. Space accepts current continuation, Ctrl+Space forces the next one, Tab cycles suggestions."

    def _build_tooltip(self, image_path: Path) -> str:
        proposals_ready = ProjectPaths.proposal_cache_path(image_path).exists()
        line_count = len(self._lines.get(image_path, []))
        ignore_count = len(self._ignore_points.get(image_path, []))
        annotated = line_count > 0
        done = self._processed_flags.get(image_path, False)
        return "\n".join(
            [
                image_path.name,
                f"Cached proposals: {'yes' if proposals_ready else 'no'}",
                f"Annotated: {'yes' if annotated else 'no'}",
                f"Done: {'yes' if done else 'no'}",
                f"Lines: {line_count}",
                f"Ignore points: {ignore_count}",
            ]
        )

    def _build_image_info_lines(self, image_path: Path, *, proposal_data: CachedProposalData | None, red_count: int) -> list[str]:
        lines = [f"Image: {image_path.name}"]
        if proposal_data is None:
            lines.extend(
                [
                    f"Assist model: {self._model_size_label()}",
                    "Proposals: not available",
                    f"Line drawing mode: {'on' if self.line_mode_checkbox.isChecked() else 'off'}",
                ]
            )
        else:
            cached_count = len(proposal_data.candidate_points)
            visible_pct = 0.0 if cached_count == 0 else (float(red_count) / float(cached_count)) * 100.0
            lines.extend(
                [
                    f"Assist model: {self._model_size_label()}",
                    f"Proposals: ready ({proposal_data.source_name})",
                    f"Line drawing mode: {'on' if self.line_mode_checkbox.isChecked() else 'off'}",
                    f"Red candidates shown: {red_count} / {cached_count} (top {visible_pct:.0f}% capped at {self.MAX_VISIBLE_CANDIDATE_POINTS})",
                    f"Suggested lines: {len(self._suggested_lines)}",
                    f"Suggested points: {len(self._suggested_points)}",
                    f"Best source score: {proposal_data.max_score * 100.0:.1f}%",
                ]
            )
        lines.extend(
            [
                f"Annotated: {'yes' if self._lines.get(image_path, []) else 'no'}",
                f"Marked done: {'yes' if self._processed_flags.get(image_path, False) else 'no'}",
                f"Saved lines: {len(self._lines.get(image_path, []))}",
                f"Ignore points: {len(self._ignore_points.get(image_path, []))}",
            ]
        )
        if self._active_chain_point is not None:
            lines.append(f"Active point: ({int(round(self._active_chain_point[0]))}, {int(round(self._active_chain_point[1]))})")
        if self._default_point is not None:
            lines.append(f"Default suggestion: ({int(round(self._default_point[0]))}, {int(round(self._default_point[1]))})")
        if self._secondary_point is not None:
            lines.append(f"Secondary suggestion: ({int(round(self._secondary_point[0]))}, {int(round(self._secondary_point[1]))})")
        return lines

    @staticmethod
    def _build_model_summary_lines() -> list[str]:
        summary_path = ProjectPaths.unet_summary_path()
        if not summary_path.exists():
            return ["U-Net model: not trained yet"]
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            return ["U-Net model: summary unavailable"]
        model_size = str(payload.get("model_size", "unknown"))
        encoder_name = str(payload.get("encoder_name", "unknown"))
        positive_count = int(payload.get("positive_count", 0))
        negative_count = int(payload.get("negative_count", 0))
        train_count = int(payload.get("train_count", 0))
        val_count = int(payload.get("val_count", 0))
        best_epoch = int(payload.get("best_epoch", 0))
        val_accuracy = float(payload.get("val_accuracy", 0.0)) * 100.0
        val_iou = float(payload.get("val_iou", 0.0))
        val_dice = float(payload.get("val_dice", 0.0))
        test_iou = float(payload.get("test_iou", 0.0))
        test_dice = float(payload.get("test_dice", 0.0))
        export_manifest = payload.get("export_manifest", {})
        slide_size = int(export_manifest.get("slide_size", 0) or 0)
        slice_step = int(export_manifest.get("slice_step", 0) or 0)
        train_triplets = int(export_manifest.get("train_exported_triplets", train_count) or train_count)
        test_triplets = int(export_manifest.get("test_exported_triplets", val_count) or val_count)
        return [
            f"U-Net model: {model_size}",
            f"U-Net encoder: {encoder_name}",
            f"U-Net supervised YES/NO: {positive_count} / {negative_count}",
            f"U-Net triplets train/test: {train_triplets} / {test_triplets}",
            f"U-Net train/val loader: {train_count} / {val_count}",
            f"U-Net slicer: {slide_size}px step {slice_step}px" if slide_size > 0 and slice_step > 0 else "U-Net slicer: n/a",
            f"U-Net best epoch: {best_epoch}",
            f"U-Net val acc: {val_accuracy:.1f}%",
            f"U-Net val IoU/Dice: {val_iou:.4f} / {val_dice:.4f}",
            f"U-Net test IoU/Dice: {test_iou:.4f} / {test_dice:.4f}",
        ]

    @staticmethod
    def _model_size_label() -> str:
        summary_path = ProjectPaths.unet_summary_path()
        if not summary_path.exists():
            return "not trained"
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            return "unknown"
        return str(payload.get("model_size", "unknown"))

    def _status_icon(self, image_path: Path) -> QIcon:
        proposals_ready = ProjectPaths.proposal_cache_path(image_path).exists()
        annotated = bool(self._lines.get(image_path))
        done = self._processed_flags.get(image_path, False)
        has_any_labels = bool(self._lines.get(image_path) or self._ignore_points.get(image_path))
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
        annotated_count = sum(1 for image_path in self._image_paths if self._lines.get(image_path))
        done_count = sum(1 for image_path in self._image_paths if self._processed_flags.get(image_path, False))
        skipped_count = sum(1 for image_path in self._image_paths if self._processed_flags.get(image_path, False) and not self._lines.get(image_path))
        self.summary_label.setText(f"Annotated images: {annotated_count} / {total_count} | Done: {done_count} | Done without lines: {skipped_count}")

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

    def _save_current_annotation(self) -> None:
        if self._current_image_path is None:
            return
        image_path = self._current_image_path
        AnnotationMetadataService.save_annotation(
            image_path,
            processed=self._processed_flags.get(image_path, False),
            lines=self._lines.get(image_path, []),
            ignore_points=self._ignore_points.get(image_path, []),
        )
        row = self._image_paths.index(image_path)
        item = self.image_list.item(row)
        if item is not None:
            item.setText(self._list_item_text(image_path))
            item.setIcon(self._status_icon(image_path))
            item.setToolTip(self._build_tooltip(image_path))
        self._update_summary_label()
