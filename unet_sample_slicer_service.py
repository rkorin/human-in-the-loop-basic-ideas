from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

from annotation_editor_service import TARGET_ENDPOINT_DIAMETER, TARGET_LINE_WIDTH
from annotation_metadata_service import AnnotationMetadataService
from project_paths import ProjectPaths
from rgb_image_service import RgbImageService

UNET_BLUE_IGNORE_RADIUS = 24
UNET_RANDOM_SEED = 42

ProgressCallback = Callable[[str], None]


@dataclass(slots=True)
class UnetExportResult:
    exported_triplets: int
    skipped_crops: int
    duplicate_triplets: int
    images_processed: int
    manifest_path: Path


class UnetSampleSlicerService:
    @classmethod
    def export_all_annotated(
        cls,
        image_paths: list[Path],
        *,
        slide_size: int,
        slice_step: int,
        no_yes_ratio: int,
        train_percent: int,
        separate_test: bool,
        progress_callback: ProgressCallback | None = None,
    ) -> UnetExportResult:
        export_root = ProjectPaths.unet_slides_dir()
        cls.clear_export_root()
        train_dir = ProjectPaths.unet_train_dir()
        test_dir = ProjectPaths.unet_test_dir()
        train_dir.mkdir(parents=True, exist_ok=True)
        if separate_test:
            test_dir.mkdir(parents=True, exist_ok=True)

        exportable = []
        for image_path in image_paths:
            if not AnnotationMetadataService.is_processed(image_path):
                continue
            saved_lines, _ignore_points = AnnotationMetadataService.load_annotation(image_path)
            if saved_lines:
                exportable.append(image_path)
        rng = np.random.default_rng(UNET_RANDOM_SEED)
        exportable = sorted(exportable)
        if exportable:
            order = rng.permutation(len(exportable))
            exportable = [exportable[int(index)] for index in order]

        train_count = int(len(exportable) * train_percent / 100.0)
        train_images = exportable[:train_count]
        test_images = exportable[train_count:] if separate_test else []

        cls._report(progress_callback, f"Exporting {len(train_images)} train images and {len(test_images)} test images...")
        train_stats = cls._export_image_set(
            train_images,
            train_dir,
            slide_size=slide_size,
            slice_step=slice_step,
            no_yes_ratio=no_yes_ratio,
            progress_callback=progress_callback,
            prefix="train",
        )
        test_stats = cls._export_image_set(
            test_images,
            test_dir,
            slide_size=slide_size,
            slice_step=slice_step,
            no_yes_ratio=no_yes_ratio,
            progress_callback=progress_callback,
            prefix="test",
        ) if separate_test else (0, 0, 0, 0)

        manifest_path = ProjectPaths.unet_export_manifest_path()
        manifest = {
            "output_root": str(export_root),
            "slide_size": int(slide_size),
            "slice_step": int(slice_step),
            "line_width": int(TARGET_LINE_WIDTH),
            "endpoint_diameter": int(TARGET_ENDPOINT_DIAMETER),
            "ignore_square_side": int(UNET_BLUE_IGNORE_RADIUS),
            "no_yes_ratio": int(no_yes_ratio),
            "train_percent": int(train_percent),
            "separate_test": bool(separate_test),
            "train_images": [image_path.name for image_path in train_images],
            "test_images": [image_path.name for image_path in test_images],
            "train_exported_triplets": int(train_stats[0]),
            "train_skipped_crops": int(train_stats[1]),
            "train_duplicates": int(train_stats[2]),
            "test_exported_triplets": int(test_stats[0]),
            "test_skipped_crops": int(test_stats[1]),
            "test_duplicates": int(test_stats[2]),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return UnetExportResult(
            exported_triplets=int(train_stats[0] + test_stats[0]),
            skipped_crops=int(train_stats[1] + test_stats[1]),
            duplicate_triplets=int(train_stats[2] + test_stats[2]),
            images_processed=int(len(train_images) + len(test_images)),
            manifest_path=manifest_path,
        )

    @staticmethod
    def clear_export_root() -> None:
        export_root = ProjectPaths.unet_slides_dir()
        if export_root.exists():
            for child in export_root.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        export_root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def _export_image_set(
        cls,
        image_paths: list[Path],
        output_dir: Path,
        *,
        slide_size: int,
        slice_step: int,
        no_yes_ratio: int,
        progress_callback: ProgressCallback | None,
        prefix: str,
    ) -> tuple[int, int, int, int]:
        exported = 0
        skipped = 0
        duplicates = 0
        processed = 0
        seen_hashes: set[str] = set()
        for index, image_path in enumerate(image_paths, start=1):
            cls._report(progress_callback, f"[{prefix}] {index}/{len(image_paths)} {image_path.name}")
            image_rgb = RgbImageService.load_rgb_array(image_path)
            saved_lines, ignore_points = AnnotationMetadataService.load_annotation(image_path)
            if not saved_lines:
                continue
            for crop_x, crop_y in cls._iter_crop_origins(image_rgb.shape[1], image_rgb.shape[0], slide_size, slice_step):
                crop_rect = (crop_x, crop_y, crop_x + slide_size, crop_y + slide_size)
                if not cls._crop_has_line_content(crop_rect, saved_lines):
                    skipped += 1
                    continue
                rgb_crop = image_rgb[crop_y:crop_y + slide_size, crop_x:crop_x + slide_size].copy()
                triplet_hash = cls._hash_rgb_crop(rgb_crop)
                if triplet_hash in seen_hashes:
                    duplicates += 1
                    continue
                seen_hashes.add(triplet_hash)
                target_mask = cls._build_target_mask(crop_rect, saved_lines, slide_size=slide_size)
                ignore_mask = cls._build_ignore_mask(
                    crop_rect,
                    ignore_points,
                    target_mask,
                    slide_size=slide_size,
                    no_yes_ratio=no_yes_ratio,
                )
                if not cls._is_valid_triplet(target_mask, ignore_mask):
                    skipped += 1
                    continue
                Image.fromarray(rgb_crop).save(output_dir / f"{triplet_hash}_rgb.png")
                Image.fromarray(target_mask).save(output_dir / f"{triplet_hash}_target.png")
                Image.fromarray(ignore_mask).save(output_dir / f"{triplet_hash}_ignore.png")
                exported += 1
            processed += 1
        return exported, skipped, duplicates, processed

    @staticmethod
    def _iter_crop_origins(image_width: int, image_height: int, slide_size: int, slice_step: int) -> list[tuple[int, int]]:
        def build_axis_positions(length: int) -> list[int]:
            if length <= slide_size:
                return [0]
            positions = list(range(0, max(1, length - slide_size + 1), slice_step))
            last = length - slide_size
            if positions[-1] != last:
                positions.append(last)
            return positions

        xs = build_axis_positions(image_width)
        ys = build_axis_positions(image_height)
        return [(x_pos, y_pos) for y_pos in ys for x_pos in xs]

    @staticmethod
    def _crop_has_line_content(crop_rect: tuple[int, int, int, int], saved_lines: list[dict]) -> bool:
        return any(
            UnetSampleSlicerService._segment_intersects_rect(
                (float(line["start"]["x"]), float(line["start"]["y"])),
                (float(line["end"]["x"]), float(line["end"]["y"])),
                crop_rect,
            )
            for line in saved_lines
        )

    @staticmethod
    def _build_target_mask(
        crop_rect: tuple[int, int, int, int],
        saved_lines: list[dict],
        *,
        slide_size: int,
    ) -> np.ndarray:
        target_image = Image.new("L", (slide_size, slide_size), 0)
        draw = ImageDraw.Draw(target_image)
        left, top, _right, _bottom = crop_rect
        endpoint_radius = TARGET_ENDPOINT_DIAMETER / 2.0
        for line in saved_lines:
            start_point = (float(line["start"]["x"]), float(line["start"]["y"]))
            end_point = (float(line["end"]["x"]), float(line["end"]["y"]))
            if not UnetSampleSlicerService._segment_intersects_rect(start_point, end_point, crop_rect):
                continue
            local_start = (start_point[0] - left, start_point[1] - top)
            local_end = (end_point[0] - left, end_point[1] - top)
            draw.line([local_start, local_end], fill=255, width=TARGET_LINE_WIDTH)
            draw.ellipse(
                (
                    local_start[0] - endpoint_radius,
                    local_start[1] - endpoint_radius,
                    local_start[0] + endpoint_radius,
                    local_start[1] + endpoint_radius,
                ),
                fill=255,
            )
            draw.ellipse(
                (
                    local_end[0] - endpoint_radius,
                    local_end[1] - endpoint_radius,
                    local_end[0] + endpoint_radius,
                    local_end[1] + endpoint_radius,
                ),
                fill=255,
            )
        return np.asarray(target_image, dtype=np.uint8)

    @staticmethod
    def _build_ignore_mask(
        crop_rect: tuple[int, int, int, int],
        ignore_points: list[dict],
        target_mask: np.ndarray,
        *,
        slide_size: int,
        no_yes_ratio: int,
    ) -> np.ndarray:
        # Reference-compatible semantics:
        #   ignore=0   -> supervised / considered in loss
        #   ignore=255 -> ignored in loss
        ignore_mask = np.full((slide_size, slide_size), 255, dtype=np.uint8)
        left, top, right, bottom = crop_rect
        for point in ignore_points:
            point_x = float(point["position"]["x"])
            point_y = float(point["position"]["y"])
            if not (left <= point_x < right and top <= point_y < bottom):
                continue
            local_x = int(round(point_x - left))
            local_y = int(round(point_y - top))
            half_side = UNET_BLUE_IGNORE_RADIUS // 2
            square_left = max(0, local_x - half_side)
            square_right = min(slide_size, local_x + half_side)
            square_top = max(0, local_y - half_side)
            square_bottom = min(slide_size, local_y + half_side)
            ignore_mask[square_top:square_bottom, square_left:square_right] = 255

        yes_mask = target_mask > 0
        ignore_mask[yes_mask] = 0

        no_mask = (target_mask == 0) & (ignore_mask == 255)
        no_indices = np.flatnonzero(no_mask.reshape(-1))
        yes_pixels = int(yes_mask.sum())
        desired_no_pixels = min(len(no_indices), yes_pixels * max(1, int(no_yes_ratio)))
        if desired_no_pixels > 0:
            seed_material = f"{left}:{top}:{slide_size}:{yes_pixels}:{no_yes_ratio}".encode("utf-8")
            seed_value = int(hashlib.sha1(seed_material).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed_value)
            chosen = rng.choice(no_indices, size=desired_no_pixels, replace=False)
            flat_ignore = ignore_mask.reshape(-1)
            flat_ignore[chosen] = 0
            ignore_mask = flat_ignore.reshape(ignore_mask.shape)
        ignore_mask[yes_mask] = 0
        return ignore_mask

    @staticmethod
    def _hash_rgb_crop(rgb_crop: np.ndarray) -> str:
        return hashlib.sha1(rgb_crop.tobytes()).hexdigest()

    @staticmethod
    def _is_valid_triplet(target_mask: np.ndarray, ignore_mask: np.ndarray) -> bool:
        yes_pixels = int((target_mask > 0).sum())
        trainable_no_pixels = int(((target_mask == 0) & (ignore_mask == 0)).sum())
        return yes_pixels > 0 and trainable_no_pixels > 0

    @staticmethod
    def _segment_intersects_rect(
        start_point: tuple[float, float],
        end_point: tuple[float, float],
        crop_rect: tuple[int, int, int, int],
    ) -> bool:
        left, top, right, bottom = crop_rect

        def point_in_rect(point: tuple[float, float]) -> bool:
            return left <= point[0] < right and top <= point[1] < bottom

        if point_in_rect(start_point) or point_in_rect(end_point):
            return True

        rect_edges = [
            ((left, top), (right, top)),
            ((right, top), (right, bottom)),
            ((right, bottom), (left, bottom)),
            ((left, bottom), (left, top)),
        ]
        return any(
            UnetSampleSlicerService._segments_intersect(start_point, end_point, edge_start, edge_end)
            for edge_start, edge_end in rect_edges
        )

    @staticmethod
    def _segments_intersect(
        a1: tuple[float, float],
        a2: tuple[float, float],
        b1: tuple[float, float],
        b2: tuple[float, float],
    ) -> bool:
        def orientation(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> int:
            value = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
            if abs(value) < 1e-9:
                return 0
            return 1 if value > 0 else 2

        def on_segment(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> bool:
            return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])

        o1 = orientation(a1, a2, b1)
        o2 = orientation(a1, a2, b2)
        o3 = orientation(b1, b2, a1)
        o4 = orientation(b1, b2, a2)

        if o1 != o2 and o3 != o4:
            return True
        if o1 == 0 and on_segment(a1, b1, a2):
            return True
        if o2 == 0 and on_segment(a1, b2, a2):
            return True
        if o3 == 0 and on_segment(b1, a1, b2):
            return True
        if o4 == 0 and on_segment(b1, a2, b2):
            return True
        return False

    @staticmethod
    def _report(callback: ProgressCallback | None, text: str) -> None:
        if callback is not None:
            callback(text)
