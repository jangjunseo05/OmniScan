"""M3: 시뮬레이션에서 밀기 동작과 밀어서 드러내기 반복."""

import math

import numpy as np
import pytest

from omniscan_sim.config import load_config
from omniscan_sim.interfaces import PushAction
from omniscan_sim.push_policy import make_policy
from omniscan_sim.scene import box_at
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_workcell import make_workcell
from omniscan_sim.task import reveal_by_pushing

STD = (0.06, 0.04, 0.03)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def push_from_behind(cfg, travel):
    offset = STD[0] / 2 + cfg.push.approach_gap + cfg.push.tool_half_depth
    return PushAction(start=(-offset, 0.0), direction=(1.0, 0.0), distance=cfg.push.approach_gap + travel, height=cfg.push.height, target_id=0)


def test_push_moves_box_by_requested_travel(cfg):
    world = SimWorld(cfg, [box_at(0, STD, 0.0, 0.0)])
    world.settle()
    workcell = make_workcell(world)
    before = world.box_pos(0)
    result = workcell.pusher.push(push_from_behind(cfg, 0.05))
    moved = world.box_pos(0) - before
    assert result.status == "pushed"
    assert moved[0] == pytest.approx(0.05, abs=0.012)
    assert abs(moved[1]) < 0.01
    assert world.box_rot(0)[2, 2] > 0.999  # 넘어지지 않았다
    # 밀고 나면 팔은 대기 자세로 돌아간다
    arm = world.arms["arm1"]
    assert np.abs(arm.joint_positions() - arm.home).max() < 0.05
    world.close()


def test_push_leaves_side_neighbor_in_place(cfg):
    world = SimWorld(cfg, [box_at(0, STD, 0.0, 0.0), box_at(1, STD, 0.0, 0.0406)])
    world.settle()
    workcell = make_workcell(world)
    neighbor_before = world.box_pos(1)
    workcell.pusher.push(push_from_behind(cfg, 0.05))
    assert np.linalg.norm(world.box_pos(1) - neighbor_before) < 0.015
    world.close()


def test_unreachable_push_is_refused(cfg):
    world = SimWorld(cfg, [box_at(0, STD, 0.0, 0.0)])
    workcell = make_workcell(world)
    far = PushAction(start=(0.0, 0.5), direction=(1.0, 0.0), distance=0.05, height=0.01)
    across = PushAction(start=(0.0, cfg.arms.arm1.tool_y_range[1] + 0.02), direction=(1.0, 0.0), distance=0.05, height=0.01)
    assert not workcell.pusher.can_push(far)
    assert not workcell.pusher.can_push(across), "건너편 가장자리는 대기 중인 Arm 2와 부딪혀 가지 않는다"
    assert workcell.pusher.push(far).status == "unreachable"
    world.close()


@pytest.mark.parametrize("seed", [0, 2, 6])
def test_reveal_makes_a_box_graspable(cfg, seed):
    """밀집도 중간, 처음에 파지 가능한 박스가 없는 시드에서 밀기 후 파지 가능한 박스가 생긴다."""
    world = SimWorld.from_density(cfg, "medium", seed)
    world.settle()
    workcell = make_workcell(world)
    result = reveal_by_pushing(workcell, make_policy("rule", cfg), int(cfg.push.max_pushes))
    assert result.graspable_before == 0
    assert result.stop_reason == "graspable"
    assert result.graspable_after >= 1
    assert 1 <= result.push_count <= int(cfg.push.max_pushes)
    assert result.fallen == 0 and world.boxes_off_surface() == []
    record = result.pushes[0]
    assert math.isclose(math.hypot(*record.direction), 1.0, abs_tol=1e-6)
    world.close()


def test_reveal_does_not_push_when_already_graspable(cfg):
    world = SimWorld.from_density(cfg, "low", 0)
    world.settle()
    result = reveal_by_pushing(make_workcell(world), make_policy("rule", cfg), 8)
    assert result.push_count == 0 and result.stop_reason == "graspable"
    world.close()
