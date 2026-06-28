from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from annotation_editor_service import AnnotationEditorService
from annotation_metadata_service import AnnotationMetadataService
from app_logging import get_logger
from project_paths import ProjectPaths
from rgb_image_service import RgbImageService
from unet_settings import PRESETS, UnetSizePreset

PROPOSAL_CACHE_VERSION = 5
PROPOSAL_STRIDE = 4
POINT_KILL_ZONE_SIDE = 24
CACHE_COVERAGE_PCT = 10
KILL_ZONE_SIZE_PIXELS = POINT_KILL_ZONE_SIDE * POINT_KILL_ZONE_SIDE
RNG_SEED = 1234
CPU_TRAIN_BATCH_SIZE = 2
CUDA_TRAIN_BATCH_SIZE = 8
CPU_TILE_BATCH_SIZE = 2
CUDA_TILE_BATCH_SIZE = 8
NUM_WORKERS = 0 if os.name == "nt" else 4
MIN_CANDIDATE_POINTS = 2
MIN_CANDIDATE_SCORE_RATIO = 0.20
MAX_START_CANDIDATE_POINTS = 50
MAX_CANDIDATE_POINTS = 2000
MAX_CACHED_TOTAL_WEIGHT_LINES = 100
MAX_CACHED_DENSITY_LINES = 100
DEFAULT_VAL_SPLIT = 0.10
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

ProgressCallback = Callable[[int, int, str], None]
DetailCallback = Callable[[str], None]
LOGGER = get_logger()
_ALBUMENTATIONS_IMPORT_ATTEMPTED = False
_ALBUMENTATIONS_MODULE = None
_ALBUMENTATIONS_TENSOR = None
_SMP_IMPORT_ATTEMPTED = False
_SMP_MODULE = None


@dataclass(frozen=True)
class RuntimePresetConfig:
    encoder_name: str
    pretrained: bool
    epochs: int
    patience: int
    min_epochs: int
    learning_rate: float
    weight_decay: float
    loss_type: str
    focal_alpha: float
    focal_gamma: float
    no_subsample_ratio: float
    use_augmentation: bool


RUNTIME_PRESET_CONFIGS: dict[str, RuntimePresetConfig] = {
    "small": RuntimePresetConfig(
        encoder_name="mobilenet_v2",
        pretrained=True,
        epochs=20,
        patience=5,
        min_epochs=5,
        learning_rate=1e-4,
        weight_decay=0.01,
        loss_type="focal",
        focal_alpha=0.60,
        focal_gamma=2.0,
        no_subsample_ratio=1.0,
        use_augmentation=True,
    ),
    "medium": RuntimePresetConfig(
        encoder_name="efficientnet-b3",
        pretrained=True,
        epochs=35,
        patience=7,
        min_epochs=7,
        learning_rate=1e-4,
        weight_decay=0.01,
        loss_type="focal",
        focal_alpha=0.60,
        focal_gamma=2.0,
        no_subsample_ratio=1.0,
        use_augmentation=True,
    ),
    "max": RuntimePresetConfig(
        encoder_name="efficientnet-b4",
        pretrained=True,
        epochs=50,
        patience=10,
        min_epochs=10,
        learning_rate=1e-4,
        weight_decay=0.01,
        loss_type="focal",
        focal_alpha=0.60,
        focal_gamma=2.0,
        no_subsample_ratio=1.0,
        use_augmentation=True,
    ),
}


@dataclass(slots=True)
class UnetTrainingResult:
    positive_count: int
    negative_count: int
    train_count: int
    val_count: int
    accuracy: float
    loss: float
    best_epoch: int
    model_path: Path
    summary_path: Path
    model_size: str
    val_iou: float
    val_dice: float
    test_iou: float
    test_dice: float


@dataclass(frozen=True)
class TripletRecord:
    rgb_path: Path
    target_path: Path
    ignore_path: Path


class UnetTripletDataset(Dataset[dict[str, torch.Tensor | str]]):
    def __init__(
        self,
        records: list[TripletRecord],
        *,
        transform: object | None,
        no_subsample_ratio: float,
        allow_no_subsample: bool,
    ) -> None:
        self._records = list(records)
        self._transform = transform
        self._no_subsample_ratio = float(no_subsample_ratio)
        self._allow_no_subsample = bool(allow_no_subsample)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        record = self._records[index]
        rgb = np.asarray(Image.open(record.rgb_path).convert("RGB"), dtype=np.uint8)
        target = np.asarray(Image.open(record.target_path).convert("L"), dtype=np.uint8)
        ignore = np.asarray(Image.open(record.ignore_path).convert("L"), dtype=np.uint8)

        if self._transform is not None:
            transformed = self._transform(image=rgb, masks=[target, ignore])
            rgb_tensor = transformed["image"]
            target_transformed, ignore_transformed = transformed["masks"]
            if isinstance(target_transformed, torch.Tensor):
                target = target_transformed.detach().cpu().numpy()
                ignore = ignore_transformed.detach().cpu().numpy()
            else:
                target = np.asarray(target_transformed)
                ignore = np.asarray(ignore_transformed)
        else:
            rgb_tensor = UnetTrainingService._rgb_tensor_from_uint8(rgb)

        target_binary = (target > 127).astype(np.float32)
        ignore_binary = (ignore > 127).astype(np.float32)

        if self._allow_no_subsample and self._no_subsample_ratio < 1.0:
            yes_mask = (target_binary == 1.0) & (ignore_binary == 0.0)
            no_mask = (target_binary == 0.0) & (ignore_binary == 0.0)
            no_indices = np.flatnonzero(no_mask.reshape(-1))
            if len(no_indices) > 0:
                rng = np.random.default_rng()
                keep_count = int(len(no_indices) * self._no_subsample_ratio)
                keep_count = max(0, min(keep_count, len(no_indices)))
                subsample_ignore = no_mask.reshape(-1).copy()
                if keep_count > 0:
                    keep_indices = rng.choice(no_indices, size=keep_count, replace=False)
                    subsample_ignore[keep_indices] = False
                ignore_binary = np.maximum(ignore_binary, subsample_ignore.reshape(ignore_binary.shape).astype(np.float32))
                if yes_mask.sum() <= 0:
                    ignore_binary = np.zeros_like(ignore_binary, dtype=np.float32)

        target_tensor = torch.from_numpy(target_binary[None, :, :]).contiguous()
        ignore_tensor = torch.from_numpy(ignore_binary[None, :, :]).contiguous()
        return {
            "image": rgb_tensor,
            "target": target_tensor,
            "ignore": ignore_tensor,
            "filename": record.rgb_path.name,
        }


class WeightedBCELoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, ignore: torch.Tensor) -> torch.Tensor:
        loss_map = self._bce(prediction, target)
        weight = 1.0 - ignore
        weighted = loss_map * weight
        return weighted.sum() / weight.sum().clamp_min(1e-8)


class FocalLoss(nn.Module):
    def __init__(self, *, alpha: float, gamma: float) -> None:
        super().__init__()
        self._alpha = float(alpha)
        self._gamma = float(gamma)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, ignore: torch.Tensor) -> torch.Tensor:
        ce_loss = F.binary_cross_entropy_with_logits(prediction, target, reduction="none")
        pred_prob = torch.sigmoid(prediction)
        p_t = pred_prob * target + (1.0 - pred_prob) * (1.0 - target)
        alpha_t = self._alpha * target + (1.0 - self._alpha) * (1.0 - target)
        loss_map = alpha_t * torch.pow(1.0 - p_t, self._gamma) * ce_loss
        weight = 1.0 - ignore
        weighted = loss_map * weight
        return weighted.sum() / weight.sum().clamp_min(1e-8)


class DiceLoss(nn.Module):
    def forward(self, prediction: torch.Tensor, target: torch.Tensor, ignore: torch.Tensor) -> torch.Tensor:
        pred_prob = torch.sigmoid(prediction)
        weight = 1.0 - ignore
        intersection = (pred_prob * target * weight).sum()
        pred_sum = (pred_prob * weight).sum()
        target_sum = (target * weight).sum()
        dice = (2.0 * intersection + 1e-8) / (pred_sum + target_sum + 1e-8)
        return 1.0 - dice


class UnetTrainingService:
    @staticmethod
    def _albumentations_modules() -> tuple[object | None, object | None]:
        global _ALBUMENTATIONS_IMPORT_ATTEMPTED
        global _ALBUMENTATIONS_MODULE
        global _ALBUMENTATIONS_TENSOR

        if not _ALBUMENTATIONS_IMPORT_ATTEMPTED:
            _ALBUMENTATIONS_IMPORT_ATTEMPTED = True
            try:
                import albumentations as albumentations_module
                from albumentations.pytorch import ToTensorV2 as tensor_transform
            except ImportError:  # pragma: no cover - environment dependency
                _ALBUMENTATIONS_MODULE = None
                _ALBUMENTATIONS_TENSOR = None
            else:
                _ALBUMENTATIONS_MODULE = albumentations_module
                _ALBUMENTATIONS_TENSOR = tensor_transform
        return _ALBUMENTATIONS_MODULE, _ALBUMENTATIONS_TENSOR

    @staticmethod
    def _segmentation_models_module() -> object | None:
        global _SMP_IMPORT_ATTEMPTED
        global _SMP_MODULE

        if not _SMP_IMPORT_ATTEMPTED:
            _SMP_IMPORT_ATTEMPTED = True
            try:
                import segmentation_models_pytorch as smp_module
            except ImportError:  # pragma: no cover - environment dependency
                _SMP_MODULE = None
            else:
                _SMP_MODULE = smp_module
        return _SMP_MODULE

    @staticmethod
    def _runtime_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    @classmethod
    def runtime_device_name(cls) -> str:
        device = cls._runtime_device()
        if device.type == "cuda":
            return torch.cuda.get_device_name(0)
        return "CPU"

    @classmethod
    def _train_batch_size(cls, device: torch.device) -> int:
        return CUDA_TRAIN_BATCH_SIZE if device.type == "cuda" else CPU_TRAIN_BATCH_SIZE

    @classmethod
    def _tile_batch_size(cls, device: torch.device) -> int:
        return CUDA_TILE_BATCH_SIZE if device.type == "cuda" else CPU_TILE_BATCH_SIZE

    @classmethod
    def retrain_from_exported_slides(
        cls,
        preset_key: str,
        *,
        progress_callback: ProgressCallback | None = None,
        detail_callback: DetailCallback | None = None,
    ) -> UnetTrainingResult:
        LOGGER.info("Retrain from triplets requested with preset=%s", preset_key)
        if preset_key not in PRESETS:
            raise ValueError(f"Unknown U-Net preset: {preset_key}")
        if preset_key not in RUNTIME_PRESET_CONFIGS:
            raise ValueError(f"Missing runtime config for preset: {preset_key}")
        if cls._segmentation_models_module() is None:
            raise ImportError("segmentation_models_pytorch is required for U-Net training in this subproject.")
        preset = PRESETS[preset_key]
        runtime = RUNTIME_PRESET_CONFIGS[preset_key]
        ProjectPaths.ensure_work_dirs()

        train_dir, test_dir = cls._triplet_dirs()
        train_records = cls._load_triplet_records(train_dir)
        test_records = cls._load_triplet_records(test_dir)
        if not train_records:
            raise ValueError(f"No train triplets were found in {train_dir}")
        cls._report_detail(
            detail_callback,
            f"Loaded triplet file lists: train={len(train_records)} test={len(test_records)}",
        )

        if test_records:
            train_records, val_records = cls._split_records(train_records, val_split=DEFAULT_VAL_SPLIT)
        else:
            train_records, val_records = cls._split_records(train_records, val_split=DEFAULT_VAL_SPLIT)
            test_records = list(val_records)
        if not val_records:
            raise ValueError("No validation triplets are available for U-Net training.")

        total_steps = runtime.epochs + 4
        cls._report_progress(progress_callback, 1, total_steps, "Loading triplets...")
        cls._report_detail(
            detail_callback,
            f"Scanning supervision masks for train+val split: {len(train_records) + len(val_records)} triplets",
        )
        positive_count, negative_count = cls._count_supervised_pixels(
            train_records + val_records,
            progress_callback=progress_callback,
            detail_callback=detail_callback,
            progress_step=1,
            progress_total=total_steps,
            stage_label="Loading triplets...",
        )
        cls._report_detail(
            detail_callback,
            f"Triplets: train={len(train_records)} val={len(val_records)} test={len(test_records)} supervised_yes={positive_count} supervised_no={negative_count}",
        )

        model, best_val_loss, best_epoch, best_val_metrics, final_test_metrics = cls._train_model(
            preset,
            runtime,
            train_records,
            val_records,
            test_records,
            progress_callback=progress_callback,
            detail_callback=detail_callback,
            progress_offset=1,
            progress_total=total_steps,
        )

        model_path = ProjectPaths.unet_model_path()
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_size": preset.key,
                "encoder_name": runtime.encoder_name,
                "pretrained": runtime.pretrained,
            },
            model_path,
        )
        summary_path = ProjectPaths.unet_summary_path()
        manifest = cls._build_training_manifest(train_dir, test_dir)
        summary_payload = {
            "model_size": preset.key,
            "device": cls.runtime_device_name(),
            "encoder_name": runtime.encoder_name,
            "pretrained": runtime.pretrained,
            "loss_type": runtime.loss_type,
            "tile_size": preset.tile_size,
            "tile_step": preset.tile_step,
            "positive_count": int(positive_count),
            "negative_count": int(negative_count),
            "train_count": int(len(train_records)),
            "val_count": int(len(val_records)),
            "test_count": int(len(test_records)),
            "epochs": runtime.epochs,
            "best_epoch": int(best_epoch),
            "val_loss": float(best_val_loss),
            "val_accuracy": float(best_val_metrics["accuracy"]),
            "val_iou": float(best_val_metrics["iou"]),
            "val_dice": float(best_val_metrics["dice"]),
            "test_accuracy": float(final_test_metrics["accuracy"]),
            "test_iou": float(final_test_metrics["iou"]),
            "test_dice": float(final_test_metrics["dice"]),
            "model_path": str(model_path),
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "export_manifest": manifest,
        }
        summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        cls.clear_all_proposal_caches()
        cls._report_progress(progress_callback, total_steps, total_steps, "U-Net retraining complete.")
        return UnetTrainingResult(
            positive_count=int(positive_count),
            negative_count=int(negative_count),
            train_count=int(len(train_records)),
            val_count=int(len(val_records)),
            accuracy=float(best_val_metrics["accuracy"]),
            loss=float(best_val_loss),
            best_epoch=int(best_epoch),
            model_path=model_path,
            summary_path=summary_path,
            model_size=preset.key,
            val_iou=float(best_val_metrics["iou"]),
            val_dice=float(best_val_metrics["dice"]),
            test_iou=float(final_test_metrics["iou"]),
            test_dice=float(final_test_metrics["dice"]),
        )

    @classmethod
    def build_and_save_proposal_cache(cls, image_path: Path) -> Path:
        return cls.build_and_save_proposal_cache_with_progress(image_path)

    @classmethod
    def build_and_save_proposal_cache_with_progress(
        cls,
        image_path: Path,
        progress_callback: ProgressCallback | None = None,
        detail_callback: DetailCallback | None = None,
    ) -> Path:
        probability_map, stride, source_name = cls.build_probability_map(
            image_path,
            progress_callback=progress_callback,
            detail_callback=detail_callback,
        )
        target_count = cls._target_candidate_count(probability_map.shape[0], probability_map.shape[1], CACHE_COVERAGE_PCT)
        saved_lines, ignore_points = AnnotationMetadataService.load_annotation(image_path)
        blocked_points = AnnotationEditorService.line_points(saved_lines) + AnnotationEditorService.ignore_positions(ignore_points)
        cls._report_detail(detail_callback, "Selecting sparse candidate points...")
        candidate_points, candidate_scores, candidate_weights = cls._build_sparse_candidates(
            probability_map,
            stride,
            target_count,
            blocked_points,
        )
        cls._report_detail(detail_callback, "Ranking cached line pairs...")
        pair_records = cls._build_cached_pair_records(
            candidate_points,
            probability_map,
            progress_callback=progress_callback,
            detail_callback=detail_callback,
        )
        output_path = ProjectPaths.proposal_cache_path(image_path)
        model_version = cls.model_version()
        cls._report_progress(progress_callback, 1, 1, f"Saving cache for {image_path.name}...")
        np.savez_compressed(
            output_path,
            version=np.asarray([PROPOSAL_CACHE_VERSION], dtype=np.int32),
            source_name=np.asarray([source_name]),
            model_version=np.asarray([model_version], dtype=np.int64),
            candidate_points=np.asarray(candidate_points, dtype=np.int32),
            candidate_scores=candidate_scores.astype(np.float32),
            candidate_weights=candidate_weights.astype(np.float32),
            stride=np.asarray([stride], dtype=np.int32),
            probability_map=probability_map.astype(np.float32),
            pair_start_points=np.asarray([item["start"] for item in pair_records], dtype=np.float32),
            pair_end_points=np.asarray([item["end"] for item in pair_records], dtype=np.float32),
            pair_total_weights=np.asarray([item["totalWeight"] for item in pair_records], dtype=np.float32),
            pair_weight_per_pixel=np.asarray([item["weightPerPixel"] for item in pair_records], dtype=np.float32),
            pair_lengths=np.asarray([item["length"] for item in pair_records], dtype=np.float32),
        )
        cls._report_detail(
            detail_callback,
            f"Saved {len(candidate_points)} candidate points and {len(pair_records)} cached pairs to {output_path.name}",
        )
        return output_path

    @classmethod
    def build_probability_map(
        cls,
        image_path: Path,
        progress_callback: ProgressCallback | None = None,
        detail_callback: DetailCallback | None = None,
    ) -> tuple[np.ndarray, int, str]:
        model, preset = cls._load_model_and_preset()
        device = next(model.parameters()).device
        cls._report_detail(
            detail_callback,
            f"Running {preset.key} U-Net inference on {device.type.upper()} tiles {preset.tile_size}/{preset.tile_step}",
        )
        image_rgb = RgbImageService.load_rgb_array(image_path)
        probability_map = cls._infer_probability_map(
            model,
            image_rgb,
            tile_size=preset.tile_size,
            tile_step=preset.tile_step,
            batch_size=cls._tile_batch_size(device),
            progress_callback=progress_callback,
            progress_label=f"Building probability map for {image_path.name}",
        )
        return probability_map, PROPOSAL_STRIDE, "U-Net"

    @staticmethod
    def clear_all_proposal_caches() -> int:
        deleted_count = 0
        for cache_path in ProjectPaths.annotations_dir().glob("*.proposal-cache.npz"):
            cache_path.unlink()
            deleted_count += 1
        return deleted_count

    @staticmethod
    def reset_all_outputs() -> int:
        deleted = UnetTrainingService.clear_all_proposal_caches()
        model_path = ProjectPaths.unet_model_path()
        summary_path = ProjectPaths.unet_summary_path()
        manifest_path = ProjectPaths.unet_export_manifest_path()
        if model_path.exists():
            model_path.unlink()
            deleted += 1
        if summary_path.exists():
            summary_path.unlink()
            deleted += 1
        if manifest_path.exists():
            manifest_path.unlink()
            deleted += 1
        if ProjectPaths.unet_slides_dir().exists():
            for file_path in ProjectPaths.unet_slides_dir().rglob("*"):
                if file_path.is_file():
                    file_path.unlink()
                    deleted += 1
        return deleted

    @staticmethod
    def model_exists() -> bool:
        return ProjectPaths.unet_model_path().exists()

    @staticmethod
    def model_version() -> int:
        model_path = ProjectPaths.unet_model_path()
        if not model_path.exists():
            return 0
        return int(model_path.stat().st_mtime)

    @staticmethod
    def proposal_cache_version() -> int:
        return PROPOSAL_CACHE_VERSION

    @classmethod
    def _build_model(cls, preset: UnetSizePreset, runtime: RuntimePresetConfig) -> nn.Module:
        smp_module = cls._segmentation_models_module()
        if smp_module is None:
            raise ImportError("segmentation_models_pytorch is required for model creation.")
        del preset
        encoder_weights = "imagenet" if runtime.pretrained else None
        return smp_module.Unet(
            encoder_name=runtime.encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
            activation=None,
        )

    @classmethod
    def _load_model_and_preset(cls) -> tuple[nn.Module, UnetSizePreset]:
        device = cls._runtime_device()
        model_path = ProjectPaths.unet_model_path()
        if not model_path.exists():
            raise FileNotFoundError(f"Model file was not found: {model_path}")
        payload = torch.load(model_path, map_location=device)
        preset_key = str(payload.get("model_size", "small"))
        if preset_key not in PRESETS or preset_key not in RUNTIME_PRESET_CONFIGS:
            preset_key = "small"
        preset = PRESETS[preset_key]
        runtime = RUNTIME_PRESET_CONFIGS[preset_key]
        model = cls._build_model(preset, runtime).to(device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        return model, preset

    @staticmethod
    def _triplet_dirs() -> tuple[Path, Path]:
        return ProjectPaths.unet_train_dir(), ProjectPaths.unet_test_dir()

    @staticmethod
    def _load_triplet_records(folder: Path) -> list[TripletRecord]:
        if not folder.exists():
            return []
        records: list[TripletRecord] = []
        for rgb_path in sorted(folder.glob("*_rgb.png")):
            stem = rgb_path.name[:-8]
            target_path = folder / f"{stem}_target.png"
            ignore_path = folder / f"{stem}_ignore.png"
            if not target_path.exists() or not ignore_path.exists():
                continue
            records.append(TripletRecord(rgb_path=rgb_path, target_path=target_path, ignore_path=ignore_path))
        return records

    @staticmethod
    def _split_records(records: list[TripletRecord], *, val_split: float) -> tuple[list[TripletRecord], list[TripletRecord]]:
        if len(records) < 2:
            return records, []
        rng = np.random.default_rng(RNG_SEED)
        order = rng.permutation(len(records))
        ordered = [records[int(index)] for index in order]
        split_index = max(1, int(len(ordered) * (1.0 - val_split)))
        split_index = min(split_index, len(ordered) - 1)
        return ordered[:split_index], ordered[split_index:]

    @staticmethod
    def _count_supervised_pixels(
        records: list[TripletRecord],
        *,
        progress_callback: ProgressCallback | None = None,
        detail_callback: DetailCallback | None = None,
        progress_step: int | None = None,
        progress_total: int | None = None,
        stage_label: str = "Loading triplets...",
    ) -> tuple[int, int]:
        positive_count = 0
        negative_count = 0
        total_records = len(records)
        for index, record in enumerate(records, start=1):
            target = np.asarray(Image.open(record.target_path).convert("L"), dtype=np.uint8)
            ignore = np.asarray(Image.open(record.ignore_path).convert("L"), dtype=np.uint8)
            considered = ignore == 0
            positive_count += int(((target > 0) & considered).sum())
            negative_count += int(((target == 0) & considered).sum())
            if (
                index == 1
                or index == total_records
                or index % 25 == 0
            ):
                message = (
                    f"{stage_label} Scanning masks {index}/{total_records} "
                    f"(YES={positive_count} NO={negative_count})"
                )
                UnetTrainingService._report_detail(detail_callback, message)
                if progress_step is not None and progress_total is not None:
                    UnetTrainingService._report_progress(progress_callback, progress_step, progress_total, message)
        return positive_count, negative_count

    @staticmethod
    def _build_training_manifest(train_dir: Path, test_dir: Path) -> dict:
        manifest_path = ProjectPaths.unet_export_manifest_path()
        if manifest_path.exists():
            try:
                return json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "train_dir": str(train_dir),
            "test_dir": str(test_dir),
            "slide_size": 0,
            "slice_step": 0,
        }

    @staticmethod
    def _build_transforms(use_augmentation: bool) -> tuple[object | None, object | None]:
        albumentations_module, tensor_transform = UnetTrainingService._albumentations_modules()
        if albumentations_module is None or tensor_transform is None:
            return None, None
        normalize = albumentations_module.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist())
        if use_augmentation:
            train_transform = albumentations_module.Compose(
                [
                    albumentations_module.HorizontalFlip(p=0.5),
                    albumentations_module.VerticalFlip(p=0.5),
                    albumentations_module.RandomRotate90(p=0.5),
                    albumentations_module.RandomBrightnessContrast(p=0.3),
                    normalize,
                    tensor_transform(),
                ]
            )
        else:
            train_transform = albumentations_module.Compose([normalize, tensor_transform()])
        eval_transform = albumentations_module.Compose([normalize, tensor_transform()])
        return train_transform, eval_transform

    @staticmethod
    def _build_criterion(runtime: RuntimePresetConfig) -> nn.Module:
        if runtime.loss_type == "bce":
            return WeightedBCELoss()
        if runtime.loss_type == "dice":
            return DiceLoss()
        return FocalLoss(alpha=runtime.focal_alpha, gamma=runtime.focal_gamma)

    @classmethod
    def _train_model(
        cls,
        preset: UnetSizePreset,
        runtime: RuntimePresetConfig,
        train_records: list[TripletRecord],
        val_records: list[TripletRecord],
        test_records: list[TripletRecord],
        *,
        progress_callback: ProgressCallback | None,
        detail_callback: DetailCallback | None,
        progress_offset: int,
        progress_total: int,
    ) -> tuple[nn.Module, float, int, dict[str, float], dict[str, float]]:
        torch.manual_seed(RNG_SEED)
        np.random.seed(RNG_SEED)
        device = cls._runtime_device()
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        train_transform, eval_transform = cls._build_transforms(runtime.use_augmentation)
        train_dataset = UnetTripletDataset(
            train_records,
            transform=train_transform,
            no_subsample_ratio=runtime.no_subsample_ratio,
            allow_no_subsample=True,
        )
        val_dataset = UnetTripletDataset(
            val_records,
            transform=eval_transform,
            no_subsample_ratio=1.0,
            allow_no_subsample=False,
        )
        test_dataset = UnetTripletDataset(
            test_records,
            transform=eval_transform,
            no_subsample_ratio=1.0,
            allow_no_subsample=False,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=min(cls._train_batch_size(device), len(train_dataset)),
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=min(cls._train_batch_size(device), len(val_dataset)),
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=device.type == "cuda",
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=min(cls._train_batch_size(device), len(test_dataset)),
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=device.type == "cuda",
        )

        model = cls._build_model(preset, runtime).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=runtime.learning_rate, weight_decay=runtime.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
        criterion = cls._build_criterion(runtime)
        best_state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        best_val_loss = float("inf")
        best_epoch = 0
        best_val_metrics = {"iou": 0.0, "dice": 0.0, "accuracy": 0.0}
        epochs_without_improvement = 0

        cls._report_detail(
            detail_callback,
            f"Training on {device.type.upper()} preset={preset.key} encoder={runtime.encoder_name} batch_size={min(cls._train_batch_size(device), len(train_dataset))} epochs={runtime.epochs} patience={runtime.patience} loss={runtime.loss_type}",
        )

        for epoch_index in range(runtime.epochs):
            cls._report_progress(
                progress_callback,
                min(progress_total, progress_offset + epoch_index + 1),
                progress_total,
                f"Training {preset.label.lower()} epoch {epoch_index + 1}/{runtime.epochs}...",
            )
            train_loss = cls._train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_metrics = cls._evaluate_model(model, val_loader, criterion, device)
            scheduler.step(val_loss)
            cls._report_detail(
                detail_callback,
                f"Epoch {epoch_index + 1:02d}/{runtime.epochs}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_iou={val_metrics['iou']:.4f} val_dice={val_metrics['dice']:.4f} val_acc={val_metrics['accuracy'] * 100.0:.1f}%",
            )
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_epoch = epoch_index + 1
                best_val_metrics = dict(val_metrics)
                best_state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                epochs_without_improvement = 0
                cls._report_detail(
                    detail_callback,
                    f"  best checkpoint updated at epoch {best_epoch}: val_loss={best_val_loss:.4f} val_iou={best_val_metrics['iou']:.4f} val_dice={best_val_metrics['dice']:.4f}",
                )
            else:
                epochs_without_improvement += 1
                if epoch_index + 1 >= runtime.min_epochs and epochs_without_improvement >= runtime.patience:
                    cls._report_detail(
                        detail_callback,
                        f"Early stopping triggered at epoch {epoch_index + 1}; restoring best epoch {best_epoch}.",
                    )
                    break

        model.load_state_dict(best_state_dict)
        model = model.to(device)
        final_test_loss, final_test_metrics = cls._evaluate_model(model, test_loader, criterion, device)
        cls._report_detail(
            detail_callback,
            f"Final test: loss={final_test_loss:.4f} iou={final_test_metrics['iou']:.4f} dice={final_test_metrics['dice']:.4f} acc={final_test_metrics['accuracy'] * 100.0:.1f}%",
        )
        return model, float(best_val_loss), int(best_epoch), best_val_metrics, final_test_metrics

    @staticmethod
    def _train_epoch(
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
    ) -> float:
        model.train()
        loss_total = 0.0
        batch_count = 0
        for batch in loader:
            images = batch["image"].to(device, non_blocking=device.type == "cuda")
            targets = batch["target"].to(device, non_blocking=device.type == "cuda")
            ignores = batch["ignore"].to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets, ignores)
            loss.backward()
            optimizer.step()
            loss_total += float(loss.item())
            batch_count += 1
        return loss_total / max(1, batch_count)

    @staticmethod
    def _evaluate_model(
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> tuple[float, dict[str, float]]:
        model.eval()
        loss_total = 0.0
        batch_count = 0
        metrics_sum: dict[str, float] = defaultdict(float)
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(device, non_blocking=device.type == "cuda")
                targets = batch["target"].to(device, non_blocking=device.type == "cuda")
                ignores = batch["ignore"].to(device, non_blocking=device.type == "cuda")
                logits = model(images)
                loss = criterion(logits, targets, ignores)
                loss_total += float(loss.item())
                batch_count += 1
                metrics = UnetTrainingService._compute_metrics(logits, targets, ignores)
                for key, value in metrics.items():
                    metrics_sum[key] += value
        divisor = max(1, batch_count)
        return (
            loss_total / divisor,
            {key: value / divisor for key, value in metrics_sum.items()},
        )

    @staticmethod
    def _compute_metrics(prediction: torch.Tensor, target: torch.Tensor, ignore: torch.Tensor) -> dict[str, float]:
        pred_prob = torch.sigmoid(prediction)
        pred_binary = (pred_prob >= 0.5).float()
        weight = 1.0 - ignore
        intersection = (pred_binary * target * weight).sum()
        union = (((pred_binary + target) > 0).float() * weight).sum()
        pred_sum = (pred_binary * weight).sum()
        target_sum = (target * weight).sum()
        correct = (((pred_binary == target).float()) * weight).sum()
        total = weight.sum()
        iou = float((intersection / (union + 1e-8)).item())
        dice = float((2.0 * intersection / (pred_sum + target_sum + 1e-8)).item())
        accuracy = float((correct / (total + 1e-8)).item())
        return {"iou": iou, "dice": dice, "accuracy": accuracy}

    @staticmethod
    def _rgb_tensor_from_uint8(rgb: np.ndarray) -> torch.Tensor:
        rgb_float = rgb.astype(np.float32) / 255.0
        rgb_float = (rgb_float - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]
        return torch.from_numpy(rgb_float).permute(2, 0, 1).contiguous()

    @classmethod
    def _infer_probability_map(
        cls,
        model: nn.Module,
        image_rgb: np.ndarray,
        *,
        tile_size: int,
        tile_step: int,
        batch_size: int,
        progress_callback: ProgressCallback | None = None,
        progress_label: str = "Building probability map",
    ) -> np.ndarray:
        device = next(model.parameters()).device
        image_height, image_width = image_rgb.shape[:2]
        tile_positions = [
            (left, top)
            for top in cls._sliding_positions(image_height, tile_size, tile_step)
            for left in cls._sliding_positions(image_width, tile_size, tile_step)
        ]
        probability_sum = np.zeros((image_height, image_width), dtype=np.float32)
        probability_count = np.zeros((image_height, image_width), dtype=np.float32)
        total_batches = max(1, (len(tile_positions) + batch_size - 1) // batch_size)
        for batch_start in range(0, len(tile_positions), batch_size):
            batch_positions = tile_positions[batch_start:batch_start + batch_size]
            batch_index = batch_start // batch_size
            cls._report_progress(
                progress_callback,
                batch_index + 1,
                total_batches,
                f"{progress_label} ({batch_index + 1}/{total_batches})...",
            )
            batch_tiles: list[torch.Tensor] = []
            batch_shapes: list[tuple[int, int]] = []
            for left, top in batch_positions:
                tile_rgb = image_rgb[top:min(image_height, top + tile_size), left:min(image_width, left + tile_size)]
                batch_shapes.append(tile_rgb.shape[:2])
                padded_tile = cls._pad_tile(tile_rgb, tile_size)
                batch_tiles.append(cls._rgb_tensor_from_uint8(padded_tile))
            batch_tensor = torch.stack(batch_tiles, dim=0).to(device)
            with torch.no_grad():
                batch_probs = torch.sigmoid(model(batch_tensor)).squeeze(1).detach().cpu().numpy()
            for local_index, (left, top) in enumerate(batch_positions):
                tile_height, tile_width = batch_shapes[local_index]
                tile_probs = batch_probs[local_index, :tile_height, :tile_width]
                probability_sum[top:top + tile_height, left:left + tile_width] += tile_probs
                probability_count[top:top + tile_height, left:left + tile_width] += 1.0
        probability_count = np.maximum(probability_count, 1.0)
        return probability_sum / probability_count

    @staticmethod
    def _sliding_positions(length: int, tile_size: int, step: int) -> list[int]:
        if length <= tile_size:
            return [0]
        positions = list(range(0, max(1, length - tile_size + 1), step))
        last_position = max(0, length - tile_size)
        if positions[-1] != last_position:
            positions.append(last_position)
        return positions

    @staticmethod
    def _pad_tile(tile_rgb: np.ndarray, tile_size: int) -> np.ndarray:
        tile_height, tile_width = tile_rgb.shape[:2]
        if tile_height == tile_size and tile_width == tile_size:
            return tile_rgb
        padded = np.zeros((tile_size, tile_size, 3), dtype=tile_rgb.dtype)
        padded[:tile_height, :tile_width] = tile_rgb
        return padded

    @classmethod
    def _build_sparse_candidates(
        cls,
        probability_map: np.ndarray,
        stride: int,
        target_count: int,
        blocked_points: list[tuple[float, float]],
    ) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
        candidates: list[tuple[int, int, float, float]] = []
        height, width = probability_map.shape
        for center_y in range(0, height, stride):
            for center_x in range(0, width, stride):
                score = float(probability_map[center_y, center_x])
                candidates.append((center_x, center_y, score, score))
        candidates.sort(key=lambda item: (item[2], item[1], item[0]), reverse=True)
        selected: list[tuple[int, int]] = []
        selected_scores: list[float] = []
        selected_weights: list[float] = []
        selected_float: list[tuple[float, float]] = []
        global_max = candidates[0][2] if candidates else 0.0
        score_threshold = global_max * MIN_CANDIDATE_SCORE_RATIO
        for point_x, point_y, score, weight in candidates:
            if len(selected) >= MIN_CANDIDATE_POINTS and score < score_threshold:
                break
            if cls._point_conflicts_with_any((float(point_x), float(point_y)), blocked_points, POINT_KILL_ZONE_SIDE):
                continue
            if cls._point_conflicts_with_any((float(point_x), float(point_y)), selected_float, POINT_KILL_ZONE_SIDE):
                continue
            selected.append((point_x, point_y))
            selected_scores.append(score)
            selected_weights.append(weight)
            selected_float.append((float(point_x), float(point_y)))
            if len(selected) >= min(MAX_CANDIDATE_POINTS, target_count):
                break
        return selected, np.asarray(selected_scores, dtype=np.float32), np.asarray(selected_weights, dtype=np.float32)

    @staticmethod
    def _point_conflicts_with_any(
        point: tuple[float, float],
        other_points: list[tuple[float, float]],
        kill_zone_side: int,
    ) -> bool:
        return any(
            abs(point[0] - other_point[0]) <= kill_zone_side
            and abs(point[1] - other_point[1]) <= kill_zone_side
            for other_point in other_points
        )

    @staticmethod
    def _target_candidate_count(image_height: int, image_width: int, coverage_pct: int) -> int:
        total_pixels = max(0, int(image_height) * int(image_width))
        if total_pixels <= 0:
            return 0
        clamped_pct = max(0.0, min(100.0, float(coverage_pct)))
        target_pixels = total_pixels * (clamped_pct / 100.0)
        return max(1, int(np.ceil(target_pixels / float(KILL_ZONE_SIZE_PIXELS))))

    @classmethod
    def _build_cached_pair_records(
        cls,
        candidate_points: list[tuple[int, int]],
        probability_map: np.ndarray,
        *,
        progress_callback: ProgressCallback | None = None,
        detail_callback: DetailCallback | None = None,
    ) -> list[dict]:
        if len(candidate_points) < 2:
            return []
        candidate_point_coords = [(float(point_x), float(point_y)) for point_x, point_y in candidate_points]
        start_points = candidate_point_coords[:min(MAX_START_CANDIDATE_POINTS, len(candidate_point_coords))]
        end_points = candidate_point_coords[:min(MAX_START_CANDIDATE_POINTS, len(candidate_point_coords))]
        ranking: list[dict] = []
        segment_score_cache: dict[tuple[tuple[float, float], tuple[float, float]], float] = {}
        total_pairs = max(
            1,
            (len(start_points) * max(0, len(start_points) - 1)) // 2
        )
        pair_counter = 0
        seen_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        cls._report_detail(
            detail_callback,
            f"Scoring cached start pairs from top {len(start_points)} x {len(end_points)} candidate points ({total_pairs} combinations)",
        )
        for start in start_points:
            for end in end_points:
                if AnnotationEditorService.point_key(start) == AnnotationEditorService.point_key(end):
                    continue
                pair_key = AnnotationEditorService.normalized_pair_key(start, end)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                pair_counter += 1
                if pair_counter == 1 or pair_counter % 64 == 0 or pair_counter == total_pairs:
                    cls._report_progress(
                        progress_callback,
                        pair_counter,
                        total_pairs,
                        f"Ranking cached line pairs for {pair_counter}/{total_pairs} combinations...",
                    )
                record = AnnotationEditorService.map_line_weight_record(start, end, probability_map, segment_score_cache)
                ranking.append({"start": start, "end": end, **record})
        top_total = sorted(ranking, key=lambda item: (-item["totalWeight"], -item["weightPerPixel"]))[:MAX_CACHED_TOTAL_WEIGHT_LINES]
        top_density = sorted(ranking, key=lambda item: (-item["weightPerPixel"], -item["totalWeight"]))[:MAX_CACHED_DENSITY_LINES]
        selected_lines: list[dict] = []
        seen_pairs.clear()
        for item in top_total + top_density:
            pair_key = AnnotationEditorService.normalized_pair_key(item["start"], item["end"])
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            selected_lines.append(item)
        return selected_lines

    @staticmethod
    def _report_progress(callback: ProgressCallback | None, current: int, total: int, text: str) -> None:
        if callback is not None:
            callback(max(0, current), max(1, total), text)

    @staticmethod
    def _report_detail(callback: DetailCallback | None, text: str) -> None:
        if callback is not None:
            callback(text)
