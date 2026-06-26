from __future__ import annotations

import json
from pathlib import Path

from project_paths import ProjectPaths


class AnnotationMetadataService:
    @staticmethod
    def load_metadata(image_path: Path) -> dict:
        metadata_path = ProjectPaths.annotation_metadata_path(image_path)
        if not metadata_path.exists():
            return {
                "image_path": str(image_path),
                "image_name": image_path.name,
                "processed": False,
                "green_points": [],
                "blue_points": [],
            }
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        payload.setdefault("image_path", str(image_path))
        payload.setdefault("image_name", image_path.name)
        payload.setdefault("processed", False)
        payload.setdefault("green_points", [])
        payload.setdefault("blue_points", [])
        return payload

    @staticmethod
    def save_metadata(
        image_path: Path,
        *,
        processed: bool | None = None,
        green_points: list[tuple[float, float]] | None = None,
        blue_points: list[tuple[float, float]] | None = None,
    ) -> Path:
        payload = AnnotationMetadataService.load_metadata(image_path)
        if processed is not None:
            payload["processed"] = bool(processed)
        if green_points is not None:
            payload["green_points"] = [{"x": float(x), "y": float(y)} for x, y in green_points]
        if blue_points is not None:
            payload["blue_points"] = [{"x": float(x), "y": float(y)} for x, y in blue_points]
        metadata_path = ProjectPaths.annotation_metadata_path(image_path)
        metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return metadata_path

    @staticmethod
    def load_points(image_path: Path) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        payload = AnnotationMetadataService.load_metadata(image_path)
        green_points = [(float(item["x"]), float(item["y"])) for item in payload.get("green_points", [])]
        blue_points = [(float(item["x"]), float(item["y"])) for item in payload.get("blue_points", [])]
        return green_points, blue_points

    @staticmethod
    def is_processed(image_path: Path) -> bool:
        return bool(AnnotationMetadataService.load_metadata(image_path).get("processed", False))
