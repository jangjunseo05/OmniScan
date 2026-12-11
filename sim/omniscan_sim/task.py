"""작업 논리. `interfaces.py`만 쓰고 장비와 시뮬레이터를 모른다."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .interfaces import Observation, PushAction, Workcell
from .push_policy import PushPolicy


@dataclass
class PushRecord:
    index: int
    target_id: int | None
    start: tuple[float, float]
    direction: tuple[float, float]
    distance: float
    graspable_before: int
    graspable_after: int
    boxes_before: int
    boxes_after: int  # 줄었다면 작업면 밖으로 떨어진 것이다
    duration: float
    status: str = "pushed"
    moved: bool = True  # 박스가 하나라도 움직였는가


@dataclass
class RevealResult:
    """밀어서 드러내기 한 번(파지 가능한 박스가 생길 때까지)의 기록."""

    observation: Observation  # 마지막 관측
    pushes: list[PushRecord] = field(default_factory=list)
    stop_reason: str = ""  # graspable, max_pushes, no_action
    graspable_before: int = 0
    boxes_before: int = 0

    @property
    def graspable_after(self) -> int:
        return len(self.observation.graspable)

    @property
    def fallen(self) -> int:
        """밀다가 작업면 밖으로 떨어진 박스 수(관측에서 사라진 박스)."""
        return self.boxes_before - len(self.observation.boxes)

    @property
    def push_count(self) -> int:
        return len(self.pushes)


def reveal_by_pushing(
    workcell: Workcell,
    policy: PushPolicy,
    max_pushes: int,
    observation: Observation | None = None,
    until: str = "first",
) -> RevealResult:
    """밀고 다시 관측하기를 되풀이한다.

    until="first": 파지 가능한 박스가 하나라도 생기면 멈춘다(작업 흐름에서 쓰는 방식).
    until="all": 보이는 박스가 모두 파지 가능해질 때까지 민다(계획서 7.1의 밀기 횟수 정의).
    """
    obs = observation or workcell.perception.observe()
    result = RevealResult(observation=obs, graspable_before=len(obs.graspable), boxes_before=len(obs.boxes))
    useless: list[PushAction] = []
    while True:
        done = len(obs.graspable) == len(obs.boxes) if until == "all" else bool(obs.graspable)
        if done or not obs.boxes:
            result.stop_reason = "graspable"
            break
        if result.push_count >= max_pushes:
            result.stop_reason = "max_pushes"
            break
        previous = result.pushes[-1] if result.pushes else None
        action: PushAction | None = next(
            (
                a
                for a in policy.propose(obs)
                if not _similar_to_any(a, useless) and not _reverses(a, previous) and workcell.pusher.can_push(a)
            ),
            None,
        )
        if action is None:
            result.stop_reason = "no_action"
            break
        outcome = workcell.pusher.push(action)
        after = workcell.perception.observe()
        moved = _boxes_moved(obs, after)
        if not moved:
            useless.append(action)  # 아무것도 움직이지 못한 밀기는 되풀이하지 않는다
        else:
            useless.clear()
        result.pushes.append(
            PushRecord(
                index=result.push_count,
                target_id=action.target_id,
                start=action.start,
                direction=action.direction,
                distance=action.distance,
                graspable_before=len(obs.graspable),
                graspable_after=len(after.graspable),
                boxes_before=len(obs.boxes),
                boxes_after=len(after.boxes),
                duration=outcome.duration,
                status=outcome.status,
                moved=moved,
            )
        )
        obs = after
        result.observation = obs
    return result


def _boxes_moved(before: Observation, after: Observation, tolerance: float = 0.003) -> bool:
    if len(before.boxes) != len(after.boxes):
        return True
    for box in before.boxes:
        other = after.by_id(box.id)
        if other is None or math.dist(box.position, other.position) > tolerance or abs(box.yaw - other.yaw) > 0.05:
            return True
    return False


def _similar_to_any(action: PushAction, others: list[PushAction]) -> bool:
    for other in others:
        same_direction = action.direction[0] * other.direction[0] + action.direction[1] * other.direction[1] > 0.9
        if action.target_id == other.target_id and same_direction and math.dist(action.start, other.start) < 0.015:
            return True
    return False


def _reverses(action: PushAction, previous: PushRecord | None) -> bool:
    """직전에 민 박스를 반대 방향으로 되미는가. 같은 박스를 앞뒤로 오가는 것을 막는다."""
    if previous is None or action.target_id != previous.target_id:
        return False
    return action.direction[0] * previous.direction[0] + action.direction[1] * previous.direction[1] < -0.7
