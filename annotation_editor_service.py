from __future__ import annotations

import numpy as np

POINT_KILL_ZONE_SIDE = 24


class AnnotationEditorService:
    @staticmethod
    def dedupe_exact_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        kept: list[tuple[float, float]] = []
        seen: set[tuple[int, int]] = set()
        for x_pos, y_pos in points:
            key = (int(round(x_pos)), int(round(y_pos)))
            if key in seen:
                continue
            seen.add(key)
            kept.append((x_pos, y_pos))
        return kept

    @staticmethod
    def filter_nonconflicting_new_points(
        new_points: list[tuple[float, float]],
        existing_points: list[tuple[float, float]],
    ) -> list[tuple[float, float]]:
        kept: list[tuple[float, float]] = []
        occupied = list(existing_points)
        for point in new_points:
            if AnnotationEditorService.point_conflicts_with_any(point, occupied):
                continue
            kept.append(point)
            occupied.append(point)
        return kept

    @staticmethod
    def build_ignore_points_for_cursor(
        center_x: float,
        center_y: float,
        cursor_size: int,
        existing_blue_points: list[tuple[float, float]],
    ) -> list[tuple[float, float]]:
        half_size = cursor_size / 2.0
        left = center_x - half_size
        top = center_y - half_size
        right = center_x + half_size
        bottom = center_y + half_size
        step = max(1, POINT_KILL_ZONE_SIDE)
        start_x = int(round(left))
        start_y = int(round(top))
        candidates: list[tuple[float, float, float]] = []
        for point_y in range(start_y, int(round(bottom)) + 1, step):
            for point_x in range(start_x, int(round(right)) + 1, step):
                distance_to_center = float(np.hypot(point_x - center_x, point_y - center_y))
                candidates.append((float(point_x), float(point_y), distance_to_center))
        candidates.sort(key=lambda item: (item[2], item[1], item[0]))
        selected: list[tuple[float, float]] = []
        for point_x, point_y, _ in candidates:
            point = (point_x, point_y)
            if AnnotationEditorService.point_conflicts_with_any(point, existing_blue_points):
                continue
            if AnnotationEditorService.point_conflicts_with_any(point, selected):
                continue
            selected.append(point)
        return selected

    @staticmethod
    def build_line_green_points(
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
    ) -> list[tuple[float, float]]:
        delta_x = end_x - start_x
        delta_y = end_y - start_y
        line_length = float(np.hypot(delta_x, delta_y))
        if line_length <= 1e-6:
            return [(start_x, start_y)]
        direction_scale = max(abs(delta_x) / line_length, abs(delta_y) / line_length)
        if direction_scale <= 1e-6:
            return [(start_x, start_y)]
        min_step = POINT_KILL_ZONE_SIDE / direction_scale
        segment_count = max(1, int(np.floor(line_length / min_step)))
        points: list[tuple[float, float]] = []
        for segment_index in range(segment_count + 1):
            t_value = segment_index / segment_count
            point_x = start_x + delta_x * t_value
            point_y = start_y + delta_y * t_value
            points.append((point_x, point_y))
        return points

    @staticmethod
    def point_conflicts_with_any(
        point: tuple[float, float],
        other_points: list[tuple[float, float]],
    ) -> bool:
        return any(
            abs(point[0] - other_point[0]) < POINT_KILL_ZONE_SIDE
            and abs(point[1] - other_point[1]) < POINT_KILL_ZONE_SIDE
            for other_point in other_points
        )

    @staticmethod
    def point_in_cursor(
        point: tuple[float, float],
        center_x: float,
        center_y: float,
        cursor_size: int,
    ) -> bool:
        half_size = cursor_size / 2.0
        return (
            center_x - half_size <= point[0] <= center_x + half_size
            and center_y - half_size <= point[1] <= center_y + half_size
        )
