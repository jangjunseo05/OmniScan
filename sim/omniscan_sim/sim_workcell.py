"""시뮬레이션 세계를 작업 논리가 쓰는 `Workcell`로 묶는다."""

from __future__ import annotations

import math

from .ik import ArmKinematics, ArmMount, GripperGeometry
from .interfaces import PlaceTarget, Workcell
from .perception_gt import GroundTruthPerception
from .primitives import ArmDriver, IKPicker, IKPusher, MotionParams
from .sim_backend import SimGraspMonitor, SimIsolationStation, SimScanStation, SimWorld

_KINEMATICS: ArmKinematics | None = None
_GRIPPER: GripperGeometry | None = None


def shared_kinematics() -> ArmKinematics:
    """기구학 모델은 한 번만 불러 같이 쓴다."""
    global _KINEMATICS
    if _KINEMATICS is None:
        _KINEMATICS = ArmKinematics()
    return _KINEMATICS


def shared_gripper() -> GripperGeometry:
    global _GRIPPER
    if _GRIPPER is None:
        _GRIPPER = GripperGeometry(shared_kinematics())
    return _GRIPPER


def make_driver(world: SimWorld, arm_name: str) -> ArmDriver:
    arm = world.arms[arm_name]
    mount = ArmMount(tuple(float(v) for v in arm.base_pos), arm.base_yaw)
    y_range = tuple(float(v) for v in world.cfg.arms[arm_name].tool_y_range)
    return ArmDriver(arm, shared_kinematics(), mount, arm.home, MotionParams.from_config(world.cfg), y_range)


def make_workcell(world: SimWorld) -> Workcell:
    cfg = world.cfg
    slot, tray = cfg.scan_slot, cfg.isolation_tray
    return Workcell(
        clock=world.clock,
        perception=GroundTruthPerception(world),
        pusher=IKPusher(make_driver(world, "arm1"), world.clock, cfg),
        work_zone=(tuple(cfg.work_zone.x_range), tuple(cfg.work_zone.y_range)),
        surface=(tuple(cfg.surface.x_range), tuple(cfg.surface.y_range)),
        picker=IKPicker(make_driver(world, "arm2"), world.clock, cfg, SimGraspMonitor(world), shared_gripper()),
        scan_station=SimScanStation(world),
        scan_target=PlaceTarget((float(slot.center[0]), float(slot.center[1])), math.radians(float(slot.yaw))),
        tray_target=PlaceTarget((float(tray.center[0]), float(tray.center[1])), 0.0),
        isolation=SimIsolationStation(world),
    )
