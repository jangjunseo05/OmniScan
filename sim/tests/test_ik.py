"""역기구학: 위치, 도구 축 아래 방향, 회전각, 관절 한계."""

import math

import numpy as np
import pytest

from omniscan_sim.ik import ArmKinematics, ArmMount, angle_diff


@pytest.fixture(scope="module")
def kin():
    return ArmKinematics()


TARGETS = [(0.15, 0.0, 0.0), (0.22, 0.08, -0.03), (0.25, -0.10, 0.02), (0.12, 0.12, -0.04), (0.28, 0.0, -0.04)]


@pytest.mark.parametrize("target", TARGETS)
def test_position_and_tool_down(kin, target):
    result = kin.solve(np.array(target))
    assert result.success
    assert kin.within_limits(result.q)
    pos, rot = kin.fk(result.q)
    assert np.linalg.norm(pos - np.array(target)) < 1e-3
    assert rot[:, 0] @ np.array([0, 0, -1.0]) > math.cos(math.radians(1.5))


@pytest.mark.parametrize("yaw_deg", [0, 30, 75, 120, 165])
def test_yaw_modulo_half_turn(kin, yaw_deg):
    yaw = math.radians(yaw_deg)
    result = kin.solve(np.array([0.2, 0.05, -0.02]), yaw=yaw)
    assert result.success
    _, rot = kin.fk(result.q)
    assert abs(angle_diff(kin.tool_yaw(rot), yaw, period=math.pi)) < math.radians(1.5)


def test_unreachable_target_reports_failure(kin):
    assert not kin.solve(np.array([0.60, 0.0, 0.0]), max_iter=60).success
    assert not kin.solve(np.array([0.20, 0.0, 0.30]), max_iter=60).success


def test_warm_start_stays_close(kin):
    first = kin.solve(np.array([0.20, 0.0, 0.0]), yaw=0.3)
    second = kin.solve(np.array([0.205, 0.0, 0.0]), yaw=0.3, q_init=first.q)
    assert second.success
    assert np.abs(second.q - first.q).max() < 0.1


def test_mount_round_trip():
    mount = ArmMount((0.1, -0.2, 0.05), math.radians(90))
    point = np.array([0.03, 0.04, 0.02])
    assert np.allclose(mount.to_world(mount.to_base(point)), point)
    # 베이스가 +y를 보면 베이스의 +x가 작업면의 +y다
    assert np.allclose(mount.to_world([0.1, 0, 0]), [0.1, -0.1, 0.05])


def test_gripper_opening_range(kin):
    closed = kin.jaw_tip_gap(kin.gripper_range[0])
    assert closed < 0.005
    assert kin.jaw_tip_gap(1.0) > 0.07
