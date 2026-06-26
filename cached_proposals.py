from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from project_paths import ProjectPaths
from rgb_image_service import RgbImageService

KILL_ZONE_SIDE = 24
WEIGHT_WINDOW_SIDE = 24


@dataclass(frozen=True)
class CachedProposalData:
    image_rgb: np.ndarray
    candidate_points: list[tuple[int, int]]
    scores: np.ndarray
    weights: np.ndarray
    stride: int
    max_score: float
    mean_score: float
    source_name: str


class CachedProposalService:
    @staticmethod
    def load(image_path: Path) -> CachedProposalData | None:
        source_payload = CachedProposalService._load_source_payload(image_path)
        if source_payload is None:
            return None
        source_name, centers, scores, weights, stride = source_payload
        try:
            image_rgb = RgbImageService.load_rgb_array(image_path)
        except Exception:
            return None
        return CachedProposalData(
            image_rgb=image_rgb,
            candidate_points=centers,
            scores=scores,
            weights=weights,
            stride=stride,
            max_score=float(scores.max()) if len(scores) else 0.0,
            mean_score=float(scores.mean()) if len(scores) else 0.0,
            source_name=source_name,
        )

    @staticmethod
    def _load_source_payload(
        image_path: Path,
    ) -> tuple[str, list[tuple[int, int]], np.ndarray, np.ndarray, int] | None:
        unet_path = ProjectPaths.unet_heatmap_path(image_path)
        cnn_path = ProjectPaths.cnn_heatmap_path(image_path)
        if unet_path.exists():
            payload = np.load(unet_path)
            red_points = [tuple(int(value) for value in item) for item in payload["red_points"]]
            scores = payload["scores"].astype(np.float32)
            weights = payload["weights"].astype(np.float32)
            stride = int(payload["stride"][0]) if "stride" in payload else KILL_ZONE_SIDE
            return ("U-Net", red_points, scores, weights, stride)
        if cnn_path.exists():
            payload = np.load(cnn_path)
            red_points = [tuple(int(value) for value in item) for item in payload["red_points"]]
            if "red_scores" in payload and "red_weights" in payload:
                scores = payload["red_scores"].astype(np.float32)
                weights = payload["red_weights"].astype(np.float32)
            else:
                centers = [tuple(int(value) for value in item) for item in payload["centers"]]
                center_lookup = {
                    (int(center_x), int(center_y)): (float(score), float(weight))
                    for (center_x, center_y), score, weight in zip(
                        centers,
                        payload["scores"].astype(np.float32),
                        payload["weights"].astype(np.float32),
                    )
                }
                scores = np.asarray([center_lookup[(x, y)][0] for x, y in red_points], dtype=np.float32)
                weights = np.asarray([center_lookup[(x, y)][1] for x, y in red_points], dtype=np.float32)
            stride = int(payload["stride"][0]) if "stride" in payload else KILL_ZONE_SIDE
            return ("CNN", red_points, scores, weights, stride)
        return None

    @staticmethod
    def build_visible_points(
        proposal_data: CachedProposalData,
        threshold_pct: int,
    ) -> list[tuple[float, float, float]]:
        candidate_count = len(proposal_data.candidate_points)
        if candidate_count == 0:
            return []
        threshold_pct = int(max(90, min(99, threshold_pct)))
        keep_fraction = (100.0 - float(threshold_pct)) / 10.0
        keep_count = max(1, int(np.ceil(candidate_count * keep_fraction)))
        keep_count = min(keep_count, candidate_count)
        return [
            (float(center_x), float(center_y), float(score))
            for (center_x, center_y), score in zip(
                proposal_data.candidate_points[:keep_count],
                proposal_data.scores[:keep_count],
            )
        ]

    @staticmethod
    def build_overlay(
        proposal_data: CachedProposalData,
        visible_points: list[tuple[float, float, float]],
    ) -> np.ndarray:
        image_height, image_width = proposal_data.image_rgb.shape[:2]
        overlay = np.zeros((image_height, image_width, 4), dtype=np.uint8)
        if visible_points:
            visible_scores = [item[2] for item in visible_points]
            visible_min = float(min(visible_scores))
            visible_max = float(max(visible_scores))
        else:
            visible_min = 0.0
            visible_max = 1.0
        for x_pos, y_pos, score in visible_points:
            CachedProposalService._paint_heat_cell(
                overlay,
                int(round(x_pos)),
                int(round(y_pos)),
                score,
                visible_min,
                visible_max,
            )
        return overlay

    @staticmethod
    def select_greedy_points(
        visible_points: list[tuple[float, float, float]],
        cursor_center: tuple[float, float],
        cursor_size: int,
        existing_points: list[tuple[float, float]],
    ) -> list[tuple[float, float]]:
        center_x, center_y = cursor_center
        half_size = cursor_size / 2.0
        candidates = [
            item for item in visible_points
            if center_x - half_size <= item[0] <= center_x + half_size
            and center_y - half_size <= item[1] <= center_y + half_size
        ]
        existing_keys = {(int(round(x_pos)), int(round(y_pos))) for x_pos, y_pos in existing_points}
        candidates = [
            item for item in candidates
            if (int(round(item[0])), int(round(item[1]))) not in existing_keys
        ]
        ranked_candidates = CachedProposalService._rank_points_by_weight(candidates, visible_points)
        selected: list[tuple[float, float]] = []
        for point_x, point_y, _score, _weight in ranked_candidates:
            if any(
                abs(point_x - kept_x) < KILL_ZONE_SIDE
                and abs(point_y - kept_y) < KILL_ZONE_SIDE
                for kept_x, kept_y in selected
            ):
                continue
            selected.append((point_x, point_y))
        return selected

    @staticmethod
    def _rank_points_by_weight(
        points: list[tuple[float, float, float]],
        all_points: list[tuple[float, float, float]],
        radius: int = WEIGHT_WINDOW_SIDE,
    ) -> list[tuple[float, float, float, float]]:
        score_lookup = {
            (int(round(x_pos)), int(round(y_pos))): float(score)
            for x_pos, y_pos, score in all_points
        }
        ranked: list[tuple[float, float, float, float]] = []
        for point_x, point_y, score in points:
            point_weight = 0.0
            center_x = int(round(point_x))
            center_y = int(round(point_y))
            for scan_y in range(center_y - radius, center_y + radius + 1):
                for scan_x in range(center_x - radius, center_x + radius + 1):
                    point_weight += score_lookup.get((scan_x, scan_y), 0.0)
            ranked.append((point_x, point_y, score, point_weight))
        ranked.sort(key=lambda item: (-item[3], -item[2], item[1], item[0]))
        return ranked

    @staticmethod
    def _paint_heat_cell(
        overlay: np.ndarray,
        center_x: int,
        center_y: int,
        score: float,
        visible_min: float,
        visible_max: float,
    ) -> None:
        if visible_max <= visible_min:
            intensity = 1.0
        else:
            intensity = (score - visible_min) / (visible_max - visible_min)
        intensity = max(0.0, min(1.0, intensity))
        alpha = int(40 + 160 * intensity)
        green = int(48 + 160 * (1.0 - intensity))
        red = int(200 + 55 * intensity)
        half_side = KILL_ZONE_SIDE // 2
        top = max(0, center_y - half_side)
        bottom = min(overlay.shape[0], center_y + half_side)
        left = max(0, center_x - half_side)
        right = min(overlay.shape[1], center_x + half_side)
        cell = overlay[top:bottom, left:right]
        if cell.size == 0:
            return
        mask = cell[..., 3] < alpha
        cell[..., 0] = np.where(mask, red, cell[..., 0])
        cell[..., 1] = np.where(mask, green, cell[..., 1])
        cell[..., 2] = np.where(mask, 80, cell[..., 2])
        cell[..., 3] = np.where(mask, alpha, cell[..., 3])
