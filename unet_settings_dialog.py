from __future__ import annotations

from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app_logging import get_logger
from project_paths import ProjectPaths
from unet_background_service import UnetBackgroundService
from unet_console_runner import launch_retrain_console
from unet_settings import DEFAULT_PRESET_KEY, PRESETS, PRESET_ORDER, UnetSettingsService, UnetSlicerSettings
from unet_training_service import UnetTrainingService

LOGGER = get_logger()


class UnetSettingsDialog(QDialog):
    def __init__(self, *, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("U-Net slicer and training")
        self.setModal(True)
        self.resize(980, 620)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        intro = QLabel(
            "Build U-Net training triplets from annotated images, then retrain the local model.\n"
            "Saved lines become target YES pixels. Blue ignore points become ignore zones."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        content_row = QHBoxLayout()
        content_row.setSpacing(12)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        model_group = QGroupBox("Model regime")
        model_layout = QVBoxLayout(model_group)
        self.radio_group = QButtonGroup(self)
        self.radio_group.buttonClicked.connect(self._refresh_preset_panel)
        for preset_key in PRESET_ORDER:
            preset = PRESETS[preset_key]
            radio = QRadioButton(preset.label)
            radio.setProperty("preset_key", preset.key)
            self.radio_group.addButton(radio)
            model_layout.addWidget(radio)
        left_layout.addWidget(model_group)

        slicer_group = QGroupBox("Slicer settings")
        slicer_layout = QFormLayout(slicer_group)
        self.slide_size_input = QSpinBox()
        self.slide_size_input.setRange(64, 4096)
        slicer_layout.addRow("Slide size", self.slide_size_input)
        self.slice_step_input = QSpinBox()
        self.slice_step_input.setRange(1, 4096)
        slicer_layout.addRow("Slice step", self.slice_step_input)
        self.no_yes_ratio_input = QSpinBox()
        self.no_yes_ratio_input.setRange(1, 1000)
        slicer_layout.addRow("NO:YES ratio", self.no_yes_ratio_input)
        self.train_percent_input = QSpinBox()
        self.train_percent_input.setRange(1, 99)
        slicer_layout.addRow("Train %", self.train_percent_input)
        self.separate_test_checkbox = QCheckBox("Separate test split")
        slicer_layout.addRow(self.separate_test_checkbox)
        left_layout.addWidget(slicer_group)

        left_layout.addStretch(1)
        content_row.addWidget(left_panel, 0)

        info_group = QGroupBox("Preset Details")
        info_layout = QVBoxLayout(info_group)
        self.preset_info = QPlainTextEdit()
        self.preset_info.setReadOnly(True)
        self.preset_info.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        info_layout.addWidget(self.preset_info, 1)
        content_row.addWidget(info_group, 1)
        layout.addLayout(content_row, 1)

        self.output_label = QLabel(f"Export root: {ProjectPaths.unet_slides_dir()}")
        self.output_label.setWordWrap(True)
        layout.addWidget(self.output_label)

        self.status_label = QLabel("Ready.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        button_row = QHBoxLayout()
        self.retrain_button = QPushButton("Export + Retrain U-Net")
        self.retrain_button.clicked.connect(self._retrain_unet)
        button_row.addWidget(self.retrain_button)
        self.reset_button = QPushButton("Reset U-Net")
        self.reset_button.clicked.connect(self._reset_unet)
        button_row.addWidget(self.reset_button)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.accept)
        button_row.addWidget(self.close_button)
        layout.addLayout(button_row)

        self._apply_settings(UnetSettingsService.load_settings())

    def _apply_settings(self, settings: UnetSlicerSettings) -> None:
        for button in self.radio_group.buttons():
            if str(button.property("preset_key")) == settings.model_size:
                button.setChecked(True)
                break
        self.slide_size_input.setValue(int(settings.slide_size))
        self.slice_step_input.setValue(int(settings.slice_step))
        self.no_yes_ratio_input.setValue(int(settings.no_yes_ratio))
        self.train_percent_input.setValue(int(settings.train_percent))
        self.separate_test_checkbox.setChecked(bool(settings.separate_test))
        self._refresh_preset_panel()
        self.output_label.setText(f"Export root: {ProjectPaths.unet_slides_dir()}")
        self.retrain_button.setText("Export + Retrain U-Net")

    def _collect_settings(self) -> UnetSlicerSettings:
        button = self.radio_group.checkedButton()
        model_size = DEFAULT_PRESET_KEY if button is None else str(button.property("preset_key") or DEFAULT_PRESET_KEY)
        return UnetSlicerSettings(
            model_size=model_size,
            slide_size=int(self.slide_size_input.value()),
            slice_step=int(self.slice_step_input.value()),
            no_yes_ratio=int(self.no_yes_ratio_input.value()),
            train_percent=int(self.train_percent_input.value()),
            separate_test=bool(self.separate_test_checkbox.isChecked()),
        )

    def _set_busy(self, is_busy: bool) -> None:
        self.retrain_button.setEnabled(not is_busy)
        self.reset_button.setEnabled(not is_busy)
        self.close_button.setEnabled(not is_busy)
        self.slide_size_input.setEnabled(not is_busy)
        self.slice_step_input.setEnabled(not is_busy)
        self.no_yes_ratio_input.setEnabled(not is_busy)
        self.train_percent_input.setEnabled(not is_busy)
        self.separate_test_checkbox.setEnabled(not is_busy)
        for button in self.radio_group.buttons():
            button.setEnabled(not is_busy)

    def _refresh_preset_panel(self) -> None:
        button = self.radio_group.checkedButton()
        preset_key = DEFAULT_PRESET_KEY if button is None else str(button.property("preset_key") or DEFAULT_PRESET_KEY)
        preset = PRESETS[preset_key]
        text = "\n".join(
            [
                f"{preset.label}",
                "",
                f"Stage",
                f"{preset.stage_title}",
                "",
                f"Intended dataset",
                f"{preset.intended_dataset}",
                "",
                f"Expected slide regime",
                f"{preset.expected_slide_regime}",
                "",
                f"Current implementation",
                f"{preset.current_impl_notes}",
                "",
                f"Architecture family",
                f"{preset.architecture_family}",
                "",
                f"Encoder strategy",
                f"{preset.encoder_strategy}",
                "",
                f"Pretraining strategy",
                f"{preset.pretrained_strategy}",
                "",
                f"Core network parameters",
                f"- base channels: {preset.base_channels}",
                f"- depth: {preset.depth}",
                f"- tile size: {preset.tile_size}",
                f"- tile step: {preset.tile_step}",
                f"- trainable parameters: {preset.parameter_count:,}",
                "",
                f"Strengths",
                f"{preset.strengths}",
                "",
                f"Risks",
                f"{preset.risks}",
                "",
                f"Recommended use",
                f"{preset.recommendation}",
                "",
                "Practical reading",
                "This panel describes both the current coded preset and the intended ML role in the staged workflow.",
                "Small is the earliest helper, medium is the main working regime, and max is the high-capacity later-stage regime.",
            ]
        )
        self.preset_info.setPlainText(text)

    def _retrain_unet(self) -> None:
        if UnetBackgroundService.is_foreground_busy():
            self.status_label.setText("Retraining is already running in a separate console window.")
            return
        settings = self._collect_settings()
        UnetSettingsService.save_settings(settings)
        try:
            launch_retrain_console(settings.model_size)
        except Exception as ex:
            LOGGER.exception("Failed to launch console retrain for preset=%s", settings.model_size)
            self.status_label.setText(f"Failed to launch retraining console: {ex}")
            return
        self.status_label.setText("Export and retraining started in a separate console window.")

    def _reset_unet(self) -> None:
        self._set_busy(True)
        UnetBackgroundService.set_foreground_busy(True)
        try:
            deleted_count = UnetTrainingService.reset_all_outputs()
            LOGGER.info("U-Net outputs reset, removed %s files", deleted_count)
        finally:
            UnetBackgroundService.set_foreground_busy(False)
        self.status_label.setText(f"Reset complete. Removed {deleted_count} U-Net files.")
        self._set_busy(False)
