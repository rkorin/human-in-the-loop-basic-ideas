from __future__ import annotations

from pathlib import Path


class ProjectPaths:
    PROJECT_DIR = Path(__file__).resolve().parent
    SOLAR_DATA_DIR = PROJECT_DIR / "solar-data"
    SOLAR_WORK_DIR = PROJECT_DIR / "solar-data-temp"
    ANNOTATIONS_DIRNAME = "annotations"
    UNET_DIRNAME = "unet"
    UNET_SLIDES_DIRNAME = "unet-slides"
    STATUS_DIRNAME = "status"
    LOGS_DIRNAME = "logs"

    @classmethod
    def rgb_tif_files(cls) -> list[Path]:
        cls.ensure_work_dirs()
        return sorted(cls.SOLAR_DATA_DIR.glob("rgb_*.tif"))

    @classmethod
    def ensure_work_dirs(cls) -> None:
        cls.SOLAR_DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.SOLAR_WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.annotations_dir().mkdir(parents=True, exist_ok=True)
        cls.unet_dir().mkdir(parents=True, exist_ok=True)
        cls.unet_slides_dir().mkdir(parents=True, exist_ok=True)
        cls.status_dir().mkdir(parents=True, exist_ok=True)
        cls.logs_dir().mkdir(parents=True, exist_ok=True)

    @classmethod
    def annotations_dir(cls) -> Path:
        return cls.SOLAR_WORK_DIR / cls.ANNOTATIONS_DIRNAME

    @classmethod
    def unet_dir(cls) -> Path:
        return cls.SOLAR_WORK_DIR / cls.UNET_DIRNAME

    @classmethod
    def status_dir(cls) -> Path:
        return cls.SOLAR_WORK_DIR / cls.STATUS_DIRNAME

    @classmethod
    def logs_dir(cls) -> Path:
        return cls.SOLAR_WORK_DIR / cls.LOGS_DIRNAME

    @classmethod
    def unet_slides_dir(cls) -> Path:
        return cls.SOLAR_WORK_DIR / cls.UNET_SLIDES_DIRNAME

    @classmethod
    def annotation_metadata_path(cls, image_path: Path) -> Path:
        cls.ensure_work_dirs()
        return cls.annotations_dir() / f"{image_path.stem}.annotation.json"

    @classmethod
    def proposal_cache_path(cls, image_path: Path) -> Path:
        cls.ensure_work_dirs()
        return cls.annotations_dir() / f"{image_path.stem}.proposal-cache.npz"

    @classmethod
    def unet_model_path(cls) -> Path:
        cls.ensure_work_dirs()
        return cls.unet_dir() / "line_assist_unet.pt"

    @classmethod
    def unet_summary_path(cls) -> Path:
        cls.ensure_work_dirs()
        return cls.unet_dir() / "training_summary.json"

    @classmethod
    def unet_settings_path(cls) -> Path:
        cls.ensure_work_dirs()
        return cls.unet_dir() / "settings.json"

    @classmethod
    def unet_train_dir(cls) -> Path:
        cls.ensure_work_dirs()
        return cls.unet_slides_dir() / "train"

    @classmethod
    def unet_test_dir(cls) -> Path:
        cls.ensure_work_dirs()
        return cls.unet_slides_dir() / "test"

    @classmethod
    def unet_export_manifest_path(cls) -> Path:
        cls.ensure_work_dirs()
        return cls.unet_slides_dir() / "unet_export_manifest.json"

    @classmethod
    def foreground_busy_flag_path(cls) -> Path:
        cls.ensure_work_dirs()
        return cls.status_dir() / "foreground-busy.flag"

    @classmethod
    def app_log_path(cls) -> Path:
        cls.ensure_work_dirs()
        return cls.logs_dir() / "app.log"
