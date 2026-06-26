from __future__ import annotations

from pathlib import Path


class ProjectPaths:
    PROJECT_DIR = Path(__file__).resolve().parent
    SOLAR_DATA_DIR = PROJECT_DIR / "solar-data"
    SOLAR_WORK_DIR = PROJECT_DIR / "solar-data-temp"
    ANNOTATIONS_DIRNAME = "annotations"

    @classmethod
    def rgb_tif_files(cls) -> list[Path]:
        cls.ensure_work_dirs()
        return sorted(cls.SOLAR_DATA_DIR.glob("rgb_*.tif"))

    @classmethod
    def ensure_work_dirs(cls) -> None:
        cls.SOLAR_DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.SOLAR_WORK_DIR.mkdir(parents=True, exist_ok=True)
        cls.annotations_dir().mkdir(parents=True, exist_ok=True)

    @classmethod
    def annotations_dir(cls) -> Path:
        return cls.SOLAR_WORK_DIR / cls.ANNOTATIONS_DIRNAME

    @classmethod
    def annotation_metadata_path(cls, image_path: Path) -> Path:
        cls.ensure_work_dirs()
        return cls.annotations_dir() / f"{image_path.stem}.annotation.json"

    @classmethod
    def cnn_heatmap_path(cls, image_path: Path) -> Path:
        cls.ensure_work_dirs()
        return cls.annotations_dir() / f"{image_path.stem}.heatmap.npz"

    @classmethod
    def unet_heatmap_path(cls, image_path: Path) -> Path:
        cls.ensure_work_dirs()
        return cls.annotations_dir() / f"{image_path.stem}.unet-model.npz"
