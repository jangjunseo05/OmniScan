"""어디를 어느 방향으로 밀지 정하는 규칙.

인지 결과(`Observation`)만 보고 밀기 후보를 좋은 순서로 낸다. 시뮬레이터를 쓰지 않는다.
정책은 두 가지다. 규칙 기반 v0와, 비교 기준으로 쓰는 무작위 밀기.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .config import Config
from .geometry import support_extent
from .interfaces import BoxObservation, Observation, PushAction

PUSHABLE_REASONS = ("blocked", "tilted", "too_wide")  # 밀어서 나아질 수 있는 파지 불가 사유


@dataclass(frozen=True)
class PushParams:
    height: float
    tool_half_depth: float
    tool_half_width: float
    approach_gap: float
    max_travel: float
    min_travel: float
    clear_gap: float
    grasp_min_width: float
    grasp_max_width: float
    finger_reach: float  # 손가락이 내려갈 자리의 길이(여유 + 두께)
    finger_width: float
    keep_y: float
    work_zone: tuple[tuple[float, float], tuple[float, float]]

    @classmethod
    def from_config(cls, cfg: Config) -> "PushParams":
        push, grasp = cfg.push, cfg.grasp
        return cls(
            height=float(push.height),
            tool_half_depth=float(push.tool_half_depth),
            tool_half_width=float(push.tool_half_width),
            approach_gap=float(push.approach_gap),
            max_travel=float(push.max_travel),
            min_travel=float(push.min_travel),
            clear_gap=float(push.clear_gap),
            grasp_min_width=float(grasp.min_width),
            grasp_max_width=float(grasp.max_width),
            finger_reach=float(grasp.finger_clearance) + float(grasp.finger_thickness),
            finger_width=float(grasp.finger_width),
            keep_y=float(push.keep_y),
            work_zone=(tuple(cfg.work_zone.x_range), tuple(cfg.work_zone.y_range)),
        )


def _half(box: BoxObservation) -> np.ndarray:
    return np.array(box.size[:2]) / 2.0


def _bottom(box: BoxObservation) -> float:
    return box.position[2] - box.size[2] / 2.0


def _same_layer(a: BoxObservation, b: BoxObservation) -> bool:
    """두 박스의 높이 범위가 겹치는가(밀 때 서로 부딪힐 수 있는가)."""
    return _bottom(a) < b.top_height - 0.004 and _bottom(b) < a.top_height - 0.004


class PushPolicy(ABC):
    name: str = "policy"

    def __init__(self, params: PushParams):
        self.params = params

    @abstractmethod
    def propose(self, obs: Observation) -> list[PushAction]:
        """밀기 후보를 좋은 순서로 낸다. 팔이 닿지 않으면 다음 후보를 쓴다."""

    # ---- 두 정책이 함께 쓰는 계산 ----
    def targets(self, obs: Observation) -> list[BoxObservation]:
        """밀 대상: 파지 불가이고, 위에 얹힌 박스가 없어 푸셔가 닿는 박스."""
        return [b for b in obs.boxes if not b.graspable and not b.has_box_on_top and b.reason in PUSHABLE_REASONS]

    def start_point(self, box: BoxObservation, direction: np.ndarray) -> np.ndarray:
        """박스의 뒤쪽(미는 방향의 반대쪽)에서 푸셔가 내려올 자리."""
        extent = support_extent(_half(box), box.yaw, direction)
        return np.array(box.position[:2]) - direction * (extent + self.params.approach_gap + self.params.tool_half_depth)

    def start_is_free(self, obs: Observation, start: np.ndarray, direction: np.ndarray, push_z: float) -> bool:
        """푸셔가 내려올 자리에 다른 물체가 없는가(높이 지도로 확인)."""
        p = self.params
        half = (p.tool_half_depth + 0.004, p.tool_half_width + 0.004)
        yaw = math.atan2(direction[1], direction[0])
        return obs.heightmap.max_height_in_rect(start, half, yaw) < push_z - 0.003

    def make_action(self, box: BoxObservation, direction: np.ndarray, travel: float) -> PushAction:
        start = self.start_point(box, direction)
        return PushAction(
            start=(float(start[0]), float(start[1])),
            direction=(float(direction[0]), float(direction[1])),
            distance=float(self.params.approach_gap + travel),
            height=float(_bottom(box) + self.params.height),
            target_id=box.id,
        )


class _Rect:
    """예측 계산용 회전 직사각형. 꼭짓점과 축을 미리 구해 둔다."""

    __slots__ = ("box", "center", "half", "axes", "moved")

    def __init__(self, box: BoxObservation):
        self.box = box
        self.center = np.array(box.position[:2], dtype=float)
        self.half = _half(box)
        c, s = math.cos(box.yaw), math.sin(box.yaw)
        self.axes = np.array([[c, s], [-s, c]])  # 길이 방향, 폭 방향
        self.moved = False

    def corners(self, shrink: float = 0.0) -> np.ndarray:
        h = self.half - shrink
        signs = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
        return self.center + (signs * h) @ self.axes


def _overlap(corners_a: np.ndarray, axes_a: np.ndarray, corners_b: np.ndarray, axes_b: np.ndarray) -> bool:
    for axis in (*axes_a, *axes_b):
        pa, pb = corners_a @ axis, corners_b @ axis
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False
    return True


class RuleBasedPushPolicy(PushPolicy):
    """규칙 기반 v0: 한 번 밀었을 때의 결과를 간단히 예측해 가장 나은 밀기를 고른다.

    후보: 푸셔가 닿는 박스마다 네 옆면의 법선 방향 × 몇 가지 거리.
    - 푸셔가 내려올 자리(대상의 뒤쪽)가 비어 있어야 한다.
    - 예측: 대상 박스가 미는 방향으로 곧게 가고, 가는 길에 닿는 박스는 함께 밀려간다.
      옆에 붙어 있기만 한 박스는 제자리에 남는다(마찰로 딸려 가는 것은 무시).
    - 밀려간 박스가 작업 구역이나 두 팔이 닿는 띠를 벗어나면 그 앞에서 멈춘다.
    - 예측한 배치에서 파지 가능해지는 박스(양옆에 손가락 틈이 생기는 박스)가 많은 밀기를 고른다.
      같으면 적게 움직이는 쪽을 고른다. 파지 가능해지는 박스가 없으면 이웃과 가장 많이 어긋나는 밀기를 낸다.
    """

    name = "rule"
    TRAVEL_STEP = 0.01

    def propose(self, obs: Observation) -> list[PushAction]:
        p = self.params
        pushable = [b for b in obs.boxes if not b.has_box_on_top and b.reason != "occluded"]
        scored: list[tuple[float, PushAction]] = []
        for box in pushable:
            layer = [o for o in obs.boxes if o.id == box.id or _same_layer(box, o)]
            push_z = _bottom(box) + p.height
            for quarter in range(4):
                angle = box.yaw + quarter * math.pi / 2.0
                direction = np.array([math.cos(angle), math.sin(angle)])
                start = self.start_point(box, direction)
                if not self.start_is_free(obs, start, direction, push_z):
                    continue
                for travel, rects in self._predict(box, direction, layer):
                    clear = sum(1 for r in rects if not r.box.has_box_on_top and self._grasp_clear(r, rects))
                    movers = sum(r.moved for r in rects)
                    if clear:
                        score = 10.0 * clear - 0.5 * movers - travel
                    else:
                        score = travel / movers  # 적은 박스를 멀리 옮길수록 이웃과 많이 어긋난다
                    scored.append((score, self.make_action(box, direction, travel)))
        scored.sort(key=lambda item: -item[0])
        return [action for _, action in scored]

    def _allowed(self, rect: _Rect, origin_y: float) -> bool:
        """박스가 그 자리에 가도 되는가: 작업 구역 안이고, 두 팔이 닿는 띠 밖으로 더 나가지 않는다."""
        zone_x, zone_y = self.params.work_zone
        corners = rect.corners()
        if corners[:, 0].min() < zone_x[0] or corners[:, 0].max() > zone_x[1]:
            return False
        if corners[:, 1].min() < zone_y[0] or corners[:, 1].max() > zone_y[1]:
            return False
        center_y = sum(zone_y) / 2.0
        offset = abs(rect.center[1] - center_y)
        return offset <= self.params.keep_y or offset <= abs(origin_y - center_y) + 1e-9

    def _predict(self, target: BoxObservation, direction: np.ndarray, layer: list[BoxObservation]):
        """대상을 밀었을 때의 배치를 거리별로 예측한다. (거리, 직사각형 목록)을 차례로 낸다."""
        p = self.params
        rects = [_Rect(b) for b in layer]
        origin_y = {r.box.id: r.center[1] for r in rects}
        next(r for r in rects if r.box.id == target.id).moved = True
        travel, results = 0.0, []
        while travel + self.TRAVEL_STEP <= p.max_travel + 1e-9:
            for r in rects:
                if r.moved:
                    r.center = r.center + direction * self.TRAVEL_STEP
            # 움직이는 박스에 닿은 박스는 함께 밀려간다.
            grew = True
            while grew:
                grew = False
                for r in rects:
                    if r.moved:
                        continue
                    if any(m.moved and _overlap(m.corners(0.001), m.axes, r.corners(), r.axes) for m in rects):
                        r.moved = True
                        r.center = r.center + direction * self.TRAVEL_STEP
                        grew = True
            if not all(self._allowed(r, origin_y[r.box.id]) for r in rects if r.moved):
                break
            travel += self.TRAVEL_STEP
            if travel >= p.min_travel - 1e-9:
                snapshot = []
                for r in rects:
                    copy = _Rect(r.box)
                    copy.center, copy.moved = r.center.copy(), r.moved
                    snapshot.append(copy)
                results.append((travel, snapshot))
        return results

    def _grasp_clear(self, rect: _Rect, rects: list[_Rect]) -> bool:
        """예측한 배치에서 이 박스의 집는 방향 양옆에 손가락이 들어갈 틈이 있는가."""
        p = self.params
        box = rect.box
        if box.tilt > math.radians(15.0):
            return False
        half = np.array([p.finger_reach / 2.0, p.finger_width / 2.0])
        signs = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
        others = [o for o in rects if o is not rect]
        for width, along in ((box.size[1], 1), (box.size[0], 0)):  # 폭 방향으로 집기, 길이 방향으로 집기
            if not p.grasp_min_width <= width <= p.grasp_max_width:
                continue
            axis = rect.axes[along]
            axes = np.array([axis, [-axis[1], axis[0]]])
            blocked = False
            for sign in (1.0, -1.0):
                finger = rect.center + sign * axis * (width / 2.0 + p.finger_reach / 2.0)
                corners = finger + (signs * half) @ axes
                if any(_overlap(corners, axes, o.corners(), o.axes) for o in others):
                    blocked = True
                    break
            if not blocked:
                return True
        return False


class RandomPushPolicy(PushPolicy):
    """무작위 밀기: 대상 박스와 방향, 거리를 무작위로 고른다. 규칙 기반 정책의 비교 기준이다.

    푸셔가 내려올 자리가 비어 있어야 한다는 조건만 규칙 기반 정책과 같다.
    """

    name = "random"

    def __init__(self, params: PushParams, seed: int = 0):
        super().__init__(params)
        self.rng = np.random.default_rng(seed)

    def propose(self, obs: Observation) -> list[PushAction]:
        p = self.params
        targets = self.targets(obs)
        actions: list[PushAction] = []
        if not targets:
            return actions
        for _ in range(60):
            box = targets[int(self.rng.integers(0, len(targets)))]
            angle = float(self.rng.uniform(-math.pi, math.pi))
            direction = np.array([math.cos(angle), math.sin(angle)])
            travel = float(self.rng.uniform(p.min_travel, p.max_travel))
            start = self.start_point(box, direction)
            if not self.start_is_free(obs, start, direction, _bottom(box) + p.height):
                continue
            actions.append(self.make_action(box, direction, travel))
            if len(actions) >= 8:
                break
        return actions


def make_policy(name: str, cfg: Config, seed: int = 0) -> PushPolicy:
    params = PushParams.from_config(cfg)
    if name == "rule":
        return RuleBasedPushPolicy(params)
    if name == "random":
        return RandomPushPolicy(params, seed)
    raise ValueError(f"알 수 없는 밀기 정책: {name}")
