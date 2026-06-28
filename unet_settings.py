from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from project_paths import ProjectPaths


@dataclass(frozen=True)
class UnetSizePreset:
    key: str
    label: str
    base_channels: int
    depth: int
    tile_size: int
    tile_step: int
    stage_title: str
    intended_dataset: str
    expected_slide_regime: str
    architecture_family: str
    encoder_strategy: str
    pretrained_strategy: str
    current_impl_notes: str
    strengths: str
    risks: str
    recommendation: str
    parameter_count: int


@dataclass(frozen=True)
class UnetSlicerSettings:
    model_size: str
    slide_size: int
    slice_step: int
    no_yes_ratio: int
    train_percent: int
    separate_test: bool


SMALL_PRESET = UnetSizePreset(
    key="small",
    label="Small Assist",
    base_channels=16,
    depth=3,
    tile_size=256,
    tile_step=128,
    stage_title="Stage 1: Early help from very little annotation",
    intended_dataset="3-4 large images with roughly 40-50 exported slides",
    expected_slide_regime="Use when the goal is to start helping after the first few contours.",
    architecture_family="Reference-style U-Net with lightweight pretrained encoder",
    encoder_strategy="MobileNetV2 encoder with U-Net decoder",
    pretrained_strategy="ImageNet-pretrained encoder, focal-loss segmentation training, augmentation enabled.",
    current_impl_notes="Fastest reference-style preset. Uses a lightweight pretrained mobile backbone for early assist rounds.",
    strengths="Much closer to the reference pipeline while staying fast enough for small iterative datasets.",
    risks="Lowest-capacity encoder of the three; may still miss larger contextual structure on hard roofs.",
    recommendation="Best for the first annotation rounds when speed matters more than final quality.",
    parameter_count=6810000,
)
MEDIUM_PRESET = UnetSizePreset(
    key="medium",
    label="Medium Assist",
    base_channels=24,
    depth=4,
    tile_size=384,
    tile_step=192,
    stage_title="Stage 2: Main working model for growing annotation volume",
    intended_dataset="10-20 annotated images with materially more shape variation",
    expected_slide_regime="Use when the starter model already helps, but suggestions need to generalize better.",
    architecture_family="Reference-style U-Net with medium pretrained encoder",
    encoder_strategy="EfficientNet-B3 encoder with U-Net decoder",
    pretrained_strategy="ImageNet-pretrained encoder, focal-loss segmentation training, augmentation enabled.",
    current_impl_notes="Main working preset. Keeps the reference architecture family but with more context and capacity than small.",
    strengths="Stronger generalization and boundary quality while still practical for iterative retraining.",
    risks="Heavier than small; retraining loop slows down on larger exports.",
    recommendation="Recommended default once the project has moved past the first few images.",
    parameter_count=17000000,
)
MAX_PRESET = UnetSizePreset(
    key="max",
    label="Max Assist",
    base_channels=32,
    depth=5,
    tile_size=512,
    tile_step=256,
    stage_title="Stage 3: High-capacity model for larger curated datasets",
    intended_dataset="100-200 annotated images or an equivalently rich exported slide set",
    expected_slide_regime="Use when the dataset is large enough to justify more capacity and more expensive retraining.",
    architecture_family="Reference-style U-Net with heavy pretrained encoder",
    encoder_strategy="EfficientNet-B4 encoder with U-Net decoder, matching the reference model family",
    pretrained_strategy="ImageNet-pretrained encoder, focal-loss segmentation training, augmentation enabled.",
    current_impl_notes="Closest preset to the reference project. Highest-capacity encoder, strongest context, slowest retrain/inference path.",
    strengths="Best current option for larger curated datasets and the closest behavior to the reference trainer.",
    risks="Expensive in VRAM and time; unnecessary for tiny datasets and easy to overkill early.",
    recommendation="Use only after the dataset is large enough that capacity becomes a benefit instead of overfitting pressure.",
    parameter_count=29300000,
)

PRESET_ORDER = ("small", "medium", "max")
PRESETS = {preset.key: preset for preset in (SMALL_PRESET, MEDIUM_PRESET, MAX_PRESET)}
DEFAULT_PRESET_KEY = SMALL_PRESET.key
DEFAULT_SETTINGS = UnetSlicerSettings(
    model_size=DEFAULT_PRESET_KEY,
    slide_size=512,
    slice_step=256,
    no_yes_ratio=10,
    train_percent=70,
    separate_test=True,
)


class UnetSettingsService:
    @staticmethod
    def load_settings() -> UnetSlicerSettings:
        settings_path = ProjectPaths.unet_settings_path()
        if not settings_path.exists():
            return DEFAULT_SETTINGS
        try:
            payload = json.loads(settings_path.read_text(encoding="utf-8"))
        except Exception:
            return DEFAULT_SETTINGS
        model_size = str(payload.get("model_size", DEFAULT_SETTINGS.model_size))
        if model_size not in PRESETS:
            model_size = DEFAULT_SETTINGS.model_size
        return UnetSlicerSettings(
            model_size=model_size,
            slide_size=max(64, int(payload.get("slide_size", DEFAULT_SETTINGS.slide_size))),
            slice_step=max(1, int(payload.get("slice_step", DEFAULT_SETTINGS.slice_step))),
            no_yes_ratio=max(1, int(payload.get("no_yes_ratio", DEFAULT_SETTINGS.no_yes_ratio))),
            train_percent=min(99, max(1, int(payload.get("train_percent", DEFAULT_SETTINGS.train_percent)))),
            separate_test=bool(payload.get("separate_test", DEFAULT_SETTINGS.separate_test)),
        )

    @staticmethod
    def save_settings(settings: UnetSlicerSettings) -> None:
        safe_settings = UnetSlicerSettings(
            model_size=settings.model_size if settings.model_size in PRESETS else DEFAULT_SETTINGS.model_size,
            slide_size=max(64, int(settings.slide_size)),
            slice_step=max(1, int(settings.slice_step)),
            no_yes_ratio=max(1, int(settings.no_yes_ratio)),
            train_percent=min(99, max(1, int(settings.train_percent))),
            separate_test=bool(settings.separate_test),
        )
        ProjectPaths.unet_settings_path().write_text(
            json.dumps(asdict(safe_settings), indent=2),
            encoding="utf-8",
        )
