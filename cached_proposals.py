from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from project_paths import ProjectPaths
from rgb_image_service import RgbImageService

KILL_ZONE_SIDE = 24


@dataclass(frozen=True)
class CachedProposalData:
    image_rgb: np.ndarray
    candidate_points: list[tuple[int, int]]
    scores: np.ndarray
    weights: np.ndarray
    probability_map: np.ndarray | None
    pair_records: list[dict]
    stride: int
    max_score: float
    mean_score: float
    source_name: str
    cache_version: int
    model_version: int


class CachedProposalService:
    @staticmethod
    def load(image_path: Path) -> CachedProposalData | None:
        source_payload = CachedProposalService._load_source_payload(image_path)
        if source_payload is None:
            return None
        source_name, candidate_points, scores, weights, stride, probability_map, cache_version, model_version, pair_records = source_payload
        try:
            image_rgb = RgbImageService.load_rgb_array(image_path)
        except Exception:
            return None
        return CachedProposalData(
            image_rgb=image_rgb,
            candidate_points=candidate_points,
            scores=scores,
            weights=weights,
            probability_map=probability_map,
            pair_records=pair_records,
            stride=stride,
            max_score=float(scores.max()) if len(scores) else 0.0,
            mean_score=float(scores.mean()) if len(scores) else 0.0,
            source_name=source_name,
            cache_version=cache_version,
            model_version=model_version,
        )

    @staticmethod
    def _load_source_payload(
        image_path: Path,
    ) -> tuple[str, list[tuple[int, int]], np.ndarray, np.ndarray, int, np.ndarray | None, int, int, list[dict]] | None:
        proposal_path = ProjectPaths.proposal_cache_path(image_path)
        if proposal_path.exists():
            payload = np.load(proposal_path)
            candidate_points = [tuple(int(value) for value in item) for item in payload["candidate_points"]]
            scores = payload["candidate_scores"].astype(np.float32)
            weights = payload["candidate_weights"].astype(np.float32)
            cache_version = int(payload["version"][0]) if "version" in payload else 0
            stride = int(payload["stride"][0]) if "stride" in payload else KILL_ZONE_SIDE
            source_name = str(payload["source_name"][0]) if "source_name" in payload else "U-Net"
            probability_map = payload["probability_map"].astype(np.float32) if "probability_map" in payload else None
            model_version = int(payload["model_version"][0]) if "model_version" in payload else 0
            pair_records: list[dict] = []
            if all(name in payload for name in ("pair_start_points", "pair_end_points", "pair_total_weights", "pair_weight_per_pixel", "pair_lengths")):
                pair_records = [
                    {
                        "start": (float(start_point[0]), float(start_point[1])),
                        "end": (float(end_point[0]), float(end_point[1])),
                        "totalWeight": float(total_weight),
                        "weightPerPixel": float(weight_per_pixel),
                        "length": float(length),
                    }
                    for start_point, end_point, total_weight, weight_per_pixel, length in zip(
                        payload["pair_start_points"],
                        payload["pair_end_points"],
                        payload["pair_total_weights"],
                        payload["pair_weight_per_pixel"],
                        payload["pair_lengths"],
                    )
                ]
            return (source_name, candidate_points, scores, weights, stride, probability_map, cache_version, model_version, pair_records)
        return None

    @staticmethod
    def build_visible_points(
        proposal_data: CachedProposalData,
        max_points: int,
    ) -> list[tuple[float, float, float]]:
        candidate_count = len(proposal_data.candidate_points)
        if candidate_count == 0:
            return []
        keep_count = max(1, int(max_points))
        keep_count = min(keep_count, candidate_count)
        return [
            (float(center_x), float(center_y), float(score))
            for (center_x, center_y), score in zip(
                proposal_data.candidate_points[:keep_count],
                proposal_data.scores[:keep_count],
            )
        ]
