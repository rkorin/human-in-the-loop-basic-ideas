from __future__ import annotations

import uuid

import numpy as np

POINT_KILL_ZONE_SIDE = 24
TARGET_LINE_WIDTH = 3
TARGET_ENDPOINT_DIAMETER = 5
MIN_LINE_LENGTH = 24.0
MIN_SCORE_SEGMENT_LENGTH = 12.0


class AnnotationEditorService:
    SegmentScoreCache = dict[tuple[tuple[float, float], tuple[float, float]], float]

    @staticmethod
    def make_line(
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
    ) -> dict:
        return {
            "id": uuid.uuid4().hex,
            "start": {"x": float(start_x), "y": float(start_y)},
            "end": {"x": float(end_x), "y": float(end_y)},
        }

    @staticmethod
    def make_ignore_point(
        x_pos: float,
        y_pos: float,
        *,
        radius: int = POINT_KILL_ZONE_SIDE,
    ) -> dict:
        return {
            "id": uuid.uuid4().hex,
            "position": {"x": float(x_pos), "y": float(y_pos)},
            "radius": int(radius),
        }

    @staticmethod
    def build_ignore_points_for_cursor(
        center_x: float,
        center_y: float,
        cursor_size: int,
        existing_ignore_points: list[dict],
    ) -> list[dict]:
        half_size = float(cursor_size) / 2.0
        left = center_x - half_size
        top = center_y - half_size
        right = center_x + half_size
        bottom = center_y + half_size
        step = max(1, POINT_KILL_ZONE_SIDE)
        start_x = int(round(left))
        start_y = int(round(top))
        existing_positions = AnnotationEditorService.ignore_positions(existing_ignore_points)
        candidates: list[tuple[float, float, float]] = []
        for point_y in range(start_y, int(round(bottom)) + 1, step):
            for point_x in range(start_x, int(round(right)) + 1, step):
                distance_to_center = float(np.hypot(point_x - center_x, point_y - center_y))
                candidates.append((float(point_x), float(point_y), distance_to_center))
        candidates.sort(key=lambda item: (item[2], item[1], item[0]))
        selected_positions: list[tuple[float, float]] = []
        created: list[dict] = []
        for point_x, point_y, _distance in candidates:
            point = (point_x, point_y)
            if AnnotationEditorService.point_conflicts_with_any(point, existing_positions):
                continue
            if AnnotationEditorService.point_conflicts_with_any(point, selected_positions):
                continue
            selected_positions.append(point)
            created.append(
                AnnotationEditorService.make_ignore_point(
                    point_x,
                    point_y,
                    radius=POINT_KILL_ZONE_SIDE,
                )
            )
        return created

    @staticmethod
    def line_endpoints(lines: list[dict]) -> list[tuple[float, float]]:
        endpoints: list[tuple[float, float]] = []
        for line in lines:
            endpoints.append((float(line["start"]["x"]), float(line["start"]["y"])))
            endpoints.append((float(line["end"]["x"]), float(line["end"]["y"])))
        return endpoints

    @staticmethod
    def line_points(lines: list[dict], *, step: int = POINT_KILL_ZONE_SIDE) -> list[tuple[float, float]]:
        sampled: list[tuple[float, float]] = []
        for line in lines:
            sampled.extend(
                AnnotationEditorService.sample_line_points(
                    float(line["start"]["x"]),
                    float(line["start"]["y"]),
                    float(line["end"]["x"]),
                    float(line["end"]["y"]),
                    step=step,
                )
            )
        return AnnotationEditorService.dedupe_exact_points(sampled)

    @staticmethod
    def ignore_positions(ignore_points: list[dict]) -> list[tuple[float, float]]:
        return [
            (float(point["position"]["x"]), float(point["position"]["y"]))
            for point in ignore_points
        ]

    @staticmethod
    def sample_line_points(
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        *,
        step: int = POINT_KILL_ZONE_SIDE,
    ) -> list[tuple[float, float]]:
        delta_x = end_x - start_x
        delta_y = end_y - start_y
        line_length = float(np.hypot(delta_x, delta_y))
        if line_length <= 1e-6:
            return [(float(start_x), float(start_y))]
        segment_count = max(1, int(np.ceil(line_length / max(1, int(step)))))
        return [
            (
                float(start_x + delta_x * (segment_index / segment_count)),
                float(start_y + delta_y * (segment_index / segment_count)),
            )
            for segment_index in range(segment_count + 1)
        ]

    @staticmethod
    def dedupe_exact_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        kept: list[tuple[float, float]] = []
        seen: set[tuple[int, int]] = set()
        for x_pos, y_pos in points:
            key = (int(round(x_pos)), int(round(y_pos)))
            if key in seen:
                continue
            seen.add(key)
            kept.append((float(x_pos), float(y_pos)))
        return kept

    @staticmethod
    def point_conflicts_with_any(
        point: tuple[float, float],
        other_points: list[tuple[float, float]],
        *,
        kill_zone_side: int = POINT_KILL_ZONE_SIDE,
    ) -> bool:
        return any(
            abs(point[0] - other_point[0]) < kill_zone_side
            and abs(point[1] - other_point[1]) < kill_zone_side
            for other_point in other_points
        )

    @staticmethod
    def point_in_cursor(
        point: tuple[float, float],
        center_x: float,
        center_y: float,
        cursor_size: int,
    ) -> bool:
        radius = cursor_size / 2.0
        return float(np.hypot(point[0] - center_x, point[1] - center_y)) <= radius

    @staticmethod
    def find_line_index_near_point(
        lines: list[dict],
        point_x: float,
        point_y: float,
        *,
        max_distance: float = 8.0,
    ) -> int | None:
        best_index: int | None = None
        best_distance = float(max_distance)
        for index, line in enumerate(lines):
            distance = AnnotationEditorService.distance_to_segment(
                (float(point_x), float(point_y)),
                (float(line["start"]["x"]), float(line["start"]["y"])),
                (float(line["end"]["x"]), float(line["end"]["y"])),
            )
            if distance <= best_distance:
                best_distance = distance
                best_index = index
        return best_index

    @staticmethod
    def distance_to_segment(
        point: tuple[float, float],
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> float:
        px, py = point
        x1, y1 = start
        x2, y2 = end
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return float(np.hypot(px - x1, py - y1))
        projection = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
        projection = max(0.0, min(1.0, projection))
        closest_x = x1 + projection * dx
        closest_y = y1 + projection * dy
        return float(np.hypot(px - closest_x, py - closest_y))

    @staticmethod
    def line_length(start: tuple[float, float], end: tuple[float, float]) -> float:
        return float(np.hypot(end[0] - start[0], end[1] - start[1]))

    @staticmethod
    def midpoint(start: tuple[float, float], end: tuple[float, float]) -> tuple[float, float]:
        return ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)

    @staticmethod
    def point_key(point: tuple[float, float]) -> tuple[int, int]:
        return (int(round(point[0])), int(round(point[1])))

    @staticmethod
    def build_score_lookup(
        points_with_scores: list[tuple[float, float, float]],
    ) -> dict[tuple[int, int], float]:
        return {
            AnnotationEditorService.point_key((point_x, point_y)): float(score)
            for point_x, point_y, score in points_with_scores
        }

    @staticmethod
    def lookup_score(
        score_lookup: dict[tuple[int, int], float],
        point: tuple[float, float],
        *,
        search_radius: int = 12,
    ) -> float:
        point_x, point_y = AnnotationEditorService.point_key(point)
        best_score = 0.0
        best_distance = float("inf")
        for scan_y in range(point_y - search_radius, point_y + search_radius + 1):
            for scan_x in range(point_x - search_radius, point_x + search_radius + 1):
                score = score_lookup.get((scan_x, scan_y))
                if score is None:
                    continue
                distance = float(np.hypot(scan_x - point_x, scan_y - point_y))
                if distance < best_distance or (distance <= best_distance and score > best_score):
                    best_distance = distance
                    best_score = score
        return best_score

    @staticmethod
    def sample_probability_map(
        probability_map: np.ndarray,
        point: tuple[float, float],
    ) -> float:
        height, width = probability_map.shape
        point_x = int(round(point[0]))
        point_y = int(round(point[1]))
        point_x = min(max(0, point_x), width - 1)
        point_y = min(max(0, point_y), height - 1)
        return float(probability_map[point_y, point_x])

    @staticmethod
    def recursive_line_score(
        start: tuple[float, float],
        end: tuple[float, float],
        score_lookup: dict[tuple[int, int], float],
        segment_cache: SegmentScoreCache | None = None,
    ) -> float:
        cache_key = AnnotationEditorService._segment_cache_key(start, end)
        if segment_cache is not None and cache_key in segment_cache:
            return float(segment_cache[cache_key])
        midpoint = AnnotationEditorService.midpoint(start, end)
        midpoint_score = AnnotationEditorService.lookup_score(score_lookup, midpoint)
        if AnnotationEditorService.line_length(start, midpoint) < MIN_SCORE_SEGMENT_LENGTH:
            left_score = AnnotationEditorService.lookup_score(score_lookup, start)
        else:
            left_score = AnnotationEditorService.recursive_line_score(start, midpoint, score_lookup, segment_cache)
        if AnnotationEditorService.line_length(midpoint, end) < MIN_SCORE_SEGMENT_LENGTH:
            right_score = AnnotationEditorService.lookup_score(score_lookup, end)
        else:
            right_score = AnnotationEditorService.recursive_line_score(midpoint, end, score_lookup, segment_cache)
        total_score = float(left_score + midpoint_score + right_score)
        if segment_cache is not None:
            segment_cache[cache_key] = total_score
        return total_score

    @staticmethod
    def recursive_map_line_score(
        start: tuple[float, float],
        end: tuple[float, float],
        probability_map: np.ndarray,
        segment_cache: SegmentScoreCache | None = None,
    ) -> float:
        cache_key = AnnotationEditorService._segment_cache_key(start, end)
        if segment_cache is not None and cache_key in segment_cache:
            return float(segment_cache[cache_key])
        midpoint = AnnotationEditorService.midpoint(start, end)
        midpoint_score = AnnotationEditorService.sample_probability_map(probability_map, midpoint)
        if AnnotationEditorService.line_length(start, midpoint) < MIN_SCORE_SEGMENT_LENGTH:
            left_score = AnnotationEditorService.sample_probability_map(probability_map, start)
        else:
            left_score = AnnotationEditorService.recursive_map_line_score(start, midpoint, probability_map, segment_cache)
        if AnnotationEditorService.line_length(midpoint, end) < MIN_SCORE_SEGMENT_LENGTH:
            right_score = AnnotationEditorService.sample_probability_map(probability_map, end)
        else:
            right_score = AnnotationEditorService.recursive_map_line_score(midpoint, end, probability_map, segment_cache)
        total_score = float(left_score + midpoint_score + right_score)
        if segment_cache is not None:
            segment_cache[cache_key] = total_score
        return total_score

    @staticmethod
    def line_weight_record(
        start: tuple[float, float],
        end: tuple[float, float],
        score_lookup: dict[tuple[int, int], float],
        segment_cache: SegmentScoreCache | None = None,
    ) -> dict:
        total_weight = AnnotationEditorService.recursive_line_score(start, end, score_lookup, segment_cache)
        length = max(1e-6, AnnotationEditorService.line_length(start, end))
        return {
            "totalWeight": float(total_weight),
            "length": float(length),
            "weightPerPixel": float(total_weight / length),
        }

    @staticmethod
    def map_line_weight_record(
        start: tuple[float, float],
        end: tuple[float, float],
        probability_map: np.ndarray,
        segment_cache: SegmentScoreCache | None = None,
    ) -> dict:
        total_weight = AnnotationEditorService.recursive_map_line_score(start, end, probability_map, segment_cache)
        length = max(1e-6, AnnotationEditorService.line_length(start, end))
        return {
            "totalWeight": float(total_weight),
            "length": float(length),
            "weightPerPixel": float(total_weight / length),
        }

    @staticmethod
    def normalized_pair_key(
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        key_start = AnnotationEditorService.point_key(start)
        key_end = AnnotationEditorService.point_key(end)
        return tuple(sorted((key_start, key_end)))  # type: ignore[return-value]

    @staticmethod
    def line_intersects_existing(
        start: tuple[float, float],
        end: tuple[float, float],
        existing_lines: list[dict],
    ) -> bool:
        for line in existing_lines:
            other_start = (float(line["start"]["x"]), float(line["start"]["y"]))
            other_end = (float(line["end"]["x"]), float(line["end"]["y"]))
            if AnnotationEditorService._shares_endpoint(start, end, other_start, other_end):
                continue
            if AnnotationEditorService.segments_intersect(start, end, other_start, other_end):
                return True
        return False

    @staticmethod
    def conflicting_line_indices(
        start: tuple[float, float],
        end: tuple[float, float],
        existing_lines: list[dict],
    ) -> list[int]:
        conflicts: list[int] = []
        for index, line in enumerate(existing_lines):
            other_start = (float(line["start"]["x"]), float(line["start"]["y"]))
            other_end = (float(line["end"]["x"]), float(line["end"]["y"]))
            if AnnotationEditorService._shares_endpoint(start, end, other_start, other_end):
                continue
            if AnnotationEditorService.segments_intersect(start, end, other_start, other_end):
                conflicts.append(index)
        return conflicts

    @staticmethod
    def segments_intersect(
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
    def nearest_point_in_cursor(
        points: list[tuple[float, float]],
        center_x: float,
        center_y: float,
        cursor_size: int,
    ) -> tuple[float, float] | None:
        candidates = [
            point for point in points
            if AnnotationEditorService.point_in_cursor(point, center_x, center_y, cursor_size)
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda point: float(np.hypot(point[0] - center_x, point[1] - center_y)))
        return candidates[0]

    @staticmethod
    def _shares_endpoint(
        start: tuple[float, float],
        end: tuple[float, float],
        other_start: tuple[float, float],
        other_end: tuple[float, float],
    ) -> bool:
        point_keys = {
            AnnotationEditorService.point_key(start),
            AnnotationEditorService.point_key(end),
        }
        other_keys = {
            AnnotationEditorService.point_key(other_start),
            AnnotationEditorService.point_key(other_end),
        }
        return bool(point_keys & other_keys)

    @staticmethod
    def _segment_cache_key(
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        left = (float(start[0]), float(start[1]))
        right = (float(end[0]), float(end[1]))
        return (left, right) if left <= right else (right, left)
