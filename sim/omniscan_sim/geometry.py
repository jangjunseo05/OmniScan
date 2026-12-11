"""평면 기하 계산. numpy만 쓴다(장비·시뮬레이터와 무관)."""

from __future__ import annotations

import math

import numpy as np


def rot2(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def yaw_to_quat(yaw: float) -> np.ndarray:
    """수직축 둘레 회전의 쿼터니언 (w, x, y, z)."""
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


def quat_to_mat(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rect_corners(center: np.ndarray, half: np.ndarray, yaw: float) -> np.ndarray:
    """회전한 직사각형의 꼭짓점 4개 (반시계 방향)."""
    local = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float) * np.asarray(half, dtype=float)
    return local @ rot2(yaw).T + np.asarray(center, dtype=float)[:2]


def rects_overlap(c1, h1, yaw1, c2, h2, yaw2, margin: float = 0.0) -> bool:
    """두 회전 직사각형이 겹치는가 (분리축 정리). margin만큼 띄워야 안 겹친 것으로 본다."""
    a = rect_corners(c1, np.asarray(h1, dtype=float) + margin / 2.0, yaw1)
    b = rect_corners(c2, np.asarray(h2, dtype=float) + margin / 2.0, yaw2)
    for yaw in (yaw1, yaw2):
        for axis in rot2(yaw).T:
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def points_in_rect(points: np.ndarray, center, half, yaw: float) -> np.ndarray:
    """점들(N×2)이 회전 직사각형 안에 있는지."""
    local = (np.asarray(points, dtype=float) - np.asarray(center, dtype=float)[:2]) @ rot2(yaw)
    return (np.abs(local[:, 0]) <= half[0]) & (np.abs(local[:, 1]) <= half[1])


def rect_inside_range(center, half, yaw: float, x_range, y_range, margin: float = 0.0) -> bool:
    """회전 직사각형이 축 정렬 범위 안에 완전히 들어가는가."""
    corners = rect_corners(center, half, yaw)
    return bool(
        corners[:, 0].min() >= x_range[0] + margin
        and corners[:, 0].max() <= x_range[1] - margin
        and corners[:, 1].min() >= y_range[0] + margin
        and corners[:, 1].max() <= y_range[1] - margin
    )


def support_extent(half, yaw: float, direction: np.ndarray) -> float:
    """직사각형 중심에서 `direction` 쪽 가장 먼 점까지의 거리."""
    local = np.asarray(direction, dtype=float)[:2] @ rot2(yaw)
    return float(abs(local[0]) * half[0] + abs(local[1]) * half[1])
