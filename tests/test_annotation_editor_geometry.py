from __future__ import annotations

import math

from annotation_editor_service import AnnotationEditorService


def test_distance_to_segment_uses_perpendicular_projection_when_inside_segment() -> None:
    distance = AnnotationEditorService.distance_to_segment((5.0, 5.0), (0.0, 0.0), (10.0, 0.0))
    assert math.isclose(distance, 5.0)


def test_distance_to_segment_clamps_to_nearest_endpoint() -> None:
    distance = AnnotationEditorService.distance_to_segment((15.0, 0.0), (0.0, 0.0), (10.0, 0.0))
    assert math.isclose(distance, 5.0)


def test_line_length_returns_euclidean_distance() -> None:
    length = AnnotationEditorService.line_length((0.0, 0.0), (3.0, 4.0))
    assert math.isclose(length, 5.0)


def test_segments_intersect_detects_crossing_segments() -> None:
    assert AnnotationEditorService.segments_intersect((0.0, 0.0), (10.0, 10.0), (0.0, 10.0), (10.0, 0.0))


def test_segments_intersect_detects_non_intersecting_segments() -> None:
    assert not AnnotationEditorService.segments_intersect((0.0, 0.0), (4.0, 0.0), (5.0, 1.0), (9.0, 1.0))


def test_sample_line_points_includes_endpoints_and_even_spacing() -> None:
    points = AnnotationEditorService.sample_line_points(0.0, 0.0, 10.0, 0.0, step=4)
    assert points == [(0.0, 0.0), (10.0 / 3.0, 0.0), (20.0 / 3.0, 0.0), (10.0, 0.0)]


def test_sample_line_points_returns_single_point_for_zero_length_line() -> None:
    points = AnnotationEditorService.sample_line_points(2.0, 3.0, 2.0, 3.0, step=8)
    assert points == [(2.0, 3.0)]
