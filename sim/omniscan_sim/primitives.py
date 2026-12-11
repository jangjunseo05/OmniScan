"""밀기, 집기, 놓기 동작.

`RobotArm` 인터페이스와 역기구학만 쓴다. 시뮬레이터를 직접 부르지 않으므로
같은 코드가 실제 Arm 1(URDF 보유)에도 쓰인다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import Config
from .ik import ArmKinematics, ArmMount
from .interfaces import Clock, PushAction, Pusher, RobotArm, SkillResult


@dataclass(frozen=True)
class MotionParams:
    free_speed: float
    max_joint_speed: float
    waypoint_step: float
    approach_height: float
    settle_time: float

    @classmethod
    def from_config(cls, cfg: Config) -> "MotionParams":
        m = cfg.motion
        return cls(float(m.free_speed), float(m.max_joint_speed), float(m.waypoint_step), float(m.approach_height), float(m.settle_time))


class ArmDriver:
    """팔 하나를 작업면 좌표로 움직인다. 도구 축은 항상 아래를 향한다."""

    def __init__(
        self,
        arm: RobotArm,
        kin: ArmKinematics,
        mount: ArmMount,
        home: np.ndarray,
        params: MotionParams,
        tool_y_range: tuple[float, float] = (-math.inf, math.inf),
    ):
        self.arm = arm
        self.kin = kin
        self.mount = mount
        self.home = np.asarray(home, dtype=float)
        self.params = params
        self.tool_y_range = tool_y_range  # 상대 팔과 부딪히지 않는 범위
        self.q = self.home.copy()  # 마지막으로 보낸 목표

    # ---- 계획 ----
    def solve(self, point, yaw: float | None, q_init: np.ndarray | None = None) -> np.ndarray | None:
        """작업면 좌표의 점에 그리퍼 끝을 두는 관절각. 닿지 않으면 None."""
        if not self.tool_y_range[0] <= point[1] <= self.tool_y_range[1]:
            return None
        base_yaw = None if yaw is None else self.mount.yaw_to_base(yaw)
        result = self.kin.solve(self.mount.to_base(point), yaw=base_yaw, q_init=q_init, max_iter=120)
        return result.q if result.success else None

    def plan_line(self, start, end, yaw: float | None, q_init: np.ndarray | None) -> list[np.ndarray] | None:
        """start에서 end까지 직선으로 가는 관절 경로. start의 해부터 포함한다."""
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        count = max(1, int(math.ceil(np.linalg.norm(end - start) / self.params.waypoint_step)))
        path, q = [], q_init
        for index in range(count + 1):
            q = self.solve(start + (end - start) * index / count, yaw, q)
            if q is None:
                return None
            if path and np.abs(q - path[-1]).max() > 0.6:
                return None  # 이웃한 점 사이에서 관절이 크게 튀면 직선을 따라가지 못한다
            path.append(q)
        return path

    # ---- 실행 ----
    def _duration(self, q_from: np.ndarray, q_to: np.ndarray, speed: float) -> float:
        tip_from, _ = self.kin.fk(q_from)
        tip_to, _ = self.kin.fk(q_to)
        by_tip = float(np.linalg.norm(tip_to - tip_from)) / speed
        by_joint = float(np.abs(q_to - q_from).max()) / self.params.max_joint_speed
        return max(by_tip, by_joint, 0.02)

    def move_to(self, q: np.ndarray, speed: float | None = None) -> None:
        speed = speed or self.params.free_speed
        self.arm.move_joints(q, self._duration(self.q, q, speed))
        self.q = np.asarray(q, dtype=float).copy()

    def follow(self, path: list[np.ndarray], speed: float | None = None) -> None:
        for q in path:
            move_needed = np.abs(q - self.q).max() > 1e-6
            if move_needed:
                self.move_to(q, speed)

    def leave_home(self, q_target: np.ndarray) -> None:
        """대기 자세에서 나간다. 먼저 접은 채로 방향을 돌리고, 그다음 팔을 편다."""
        turned = self.q.copy()
        turned[0] = q_target[0]
        self.move_to(turned)
        self.move_to(q_target)

    def go_home(self) -> None:
        """대기 자세로 돌아간다. 먼저 팔을 접고, 그다음 방향을 돌린다."""
        folded = self.home.copy()
        folded[0] = self.q[0]
        self.move_to(folded)
        self.move_to(self.home)

    def settle(self) -> None:
        self.arm.wait(self.params.settle_time)

    def tracking_error(self) -> float:
        """마지막 목표와 실제 관절각의 차이(rad). 크면 무언가에 막힌 것이다."""
        return float(np.abs(self.arm.joint_positions() - self.q).max())

    def tip(self) -> np.ndarray:
        """마지막 목표 자세에서 그리퍼 끝의 위치(작업면 좌표)."""
        return self.mount.to_world(self.kin.fk(self.q)[0])


class IKPusher(Pusher):
    """Arm 1의 밀기: 접근 → 내리기 → 밀기 → 물러나기 → 올리기 → 대기 자세.

    밀다가 관절이 목표를 따라가지 못하면(박스가 끼어 막힘) 그 자리에서 멈춘다.
    결과 status: pushed, stalled, unreachable
    """

    def __init__(self, driver: ArmDriver, clock: Clock, cfg: Config):
        self.driver = driver
        self.clock = clock
        self.speed = float(cfg.push.speed)
        self.closed = math.radians(float(cfg.push.gripper_closed))
        self.retreat = float(cfg.push.retreat)
        self.stall_error = float(cfg.push.stall_error)
        self._plan_cache: tuple[PushAction, dict] | None = None

    def _plan(self, action: PushAction) -> dict | None:
        if self._plan_cache is not None and self._plan_cache[0] == action:
            return self._plan_cache[1]
        driver = self.driver
        top = driver.params.approach_height
        start = np.array([*action.start, action.height])
        end = np.array([*action.end, action.height])
        # 닫은 그리퍼의 넓은 면이 미는 방향을 보게 한다(집는 방향이 미는 방향과 직각).
        yaw = math.atan2(action.direction[1], action.direction[0]) + math.pi / 2.0
        plan = None
        above = driver.solve([start[0], start[1], top], yaw)
        down = above is not None and driver.plan_line([start[0], start[1], top], start, yaw, above)
        push = down and driver.plan_line(start, end, yaw, down[-1])
        if push:
            plan = {"above": above, "down": down, "push": push, "yaw": yaw}
        self._plan_cache = (action, plan)
        return plan

    def can_push(self, action: PushAction) -> bool:
        return self._plan(action) is not None

    def push(self, action: PushAction) -> SkillResult:
        started = self.clock.now()
        plan = self._plan(action)
        if plan is None:
            return SkillResult(False, "unreachable", 0.0, "역기구학으로 밀기 경로를 만들지 못했다")
        driver = self.driver
        driver.arm.set_gripper(self.closed, 0.2)
        driver.leave_home(plan["above"])
        driver.follow(plan["down"])
        driver.settle()
        yaw = plan["yaw"]
        if driver.tracking_error() > self.stall_error:
            status = "blocked"  # 내려가는 길에 무언가에 걸렸다. 밀지 않고 돌아간다
        else:
            status = "pushed"
            for q in plan["push"][1:]:
                driver.move_to(q, self.speed)
                if driver.tracking_error() > self.stall_error:
                    status = "stalled"
                    break
            driver.settle()
            # 박스 옆면에서 조금 물러난 뒤 올린다. 바로 올리면 패드 마찰로 박스가 딸려 올라간다.
            tip = driver.tip()
            back = tip - np.array([*action.direction, 0.0]) * self.retreat
            driver.follow(driver.plan_line(tip, back, yaw, driver.q) or [], self.speed)
        tip = driver.tip()
        up = driver.plan_line(tip, [tip[0], tip[1], driver.params.approach_height], yaw, driver.q)
        driver.follow(up or [])
        driver.go_home()
        driver.settle()
        return SkillResult(status != "blocked", status, self.clock.now() - started)
