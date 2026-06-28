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
                "lines": [],
                "ignore_points": [],
            }
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        payload.setdefault("image_path", str(image_path))
        payload.setdefault("image_name", image_path.name)
        payload.setdefault("processed", False)
        payload.setdefault("lines", [])
        payload.setdefault("ignore_points", [])
        return payload

    @staticmethod
    def load_annotation(image_path: Path) -> tuple[list[dict], list[dict]]:
        payload = AnnotationMetadataService.load_metadata(image_path)
        lines = [
            {
                "id": str(item.get("id", f"line-{index}")),
                "start": {"x": float(item["start"]["x"]), "y": float(item["start"]["y"])},
                "end": {"x": float(item["end"]["x"]), "y": float(item["end"]["y"])},
            }
            for index, item in enumerate(payload.get("lines", []))
            if "start" in item and "end" in item
        ]
        ignore_points = [
            {
                "id": str(item.get("id", f"ignore-{index}")),
                "position": {
                    "x": float(item["position"]["x"]),
                    "y": float(item["position"]["y"]),
                },
                "radius": int(item.get("radius", 24)),
            }
            for index, item in enumerate(payload.get("ignore_points", []))
            if "position" in item
        ]
        return lines, ignore_points

    @staticmethod
    def save_annotation(
        image_path: Path,
        *,
        processed: bool | None = None,
        lines: list[dict] | None = None,
        ignore_points: list[dict] | None = None,
    ) -> Path:
        payload = AnnotationMetadataService.load_metadata(image_path)
        if processed is not None:
            payload["processed"] = bool(processed)
        if lines is not None:
            payload["lines"] = [
                {
                    "id": str(line.get("id", "")),
                    "start": {"x": float(line["start"]["x"]), "y": float(line["start"]["y"])},
                    "end": {"x": float(line["end"]["x"]), "y": float(line["end"]["y"])},
                }
                for line in lines
            ]
        if ignore_points is not None:
            payload["ignore_points"] = [
                {
                    "id": str(point.get("id", "")),
                    "position": {
                        "x": float(point["position"]["x"]),
                        "y": float(point["position"]["y"]),
                    },
                    "radius": int(point.get("radius", 24)),
                }
                for point in ignore_points
            ]
        metadata_path = ProjectPaths.annotation_metadata_path(image_path)
        metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return metadata_path

    @staticmethod
    def is_processed(image_path: Path) -> bool:
        return bool(AnnotationMetadataService.load_metadata(image_path).get("processed", False))
