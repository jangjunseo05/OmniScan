"""시뮬레이터 없이 인지 결과를 만드는 테스트용 도우미."""

from __future__ import annotations

import math

import numpy as np

from omniscan_sim.geometry import points_in_rect
from omniscan_sim.interfaces import BarcodeFace, BoxObservation, HeightMap, Observation


def fake_box(box_id, x, y, yaw=0.0, size=(0.06, 0.04, 0.03), graspable=False, reason="blocked", z_bottom=0.0, **extra):
    return BoxObservation(
        id=box_id,
        position=(x, y, z_bottom + size[2] / 2.0),
        yaw=yaw,
        occlusion_ratio=0.0,
        graspable=graspable,
        barcode_face=BarcodeFace.TOP,
        size=size,
        reason="" if graspable else reason,
        grasp_yaw=yaw + math.pi / 2.0 if graspable else None,
        grasp_width=size[1] if graspable else None,
        **extra,
    )


def fake_observation(boxes, extent=0.2, step=0.004) -> Observation:
    """박스 윗면과 바닥을 격자 점으로 채운 높이 지도를 붙여 관측을 만든다."""
    axis = np.arange(-extent, extent + step / 2, step)
    xs, ys = np.meshgrid(axis, axis)
    points = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    owner = np.full(len(points), -1, dtype=int)
    for box in sorted(boxes, key=lambda b: b.top_height):
        inside = points_in_rect(points[:, :2], box.position[:2], np.array(box.size[:2]) / 2.0, box.yaw)
        points[inside, 2] = box.top_height
        owner[inside] = box.id
    return Observation(tuple(boxes), HeightMap(points, owner), stamp=0.0, compute_ms=0.0)
