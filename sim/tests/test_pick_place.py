"""M4: 집어서 바르게 놓기, 성공 판정, 이중 집기 판정."""

import dataclasses
import math

import numpy as np
import pytest

from omniscan_sim.config import load_config
from omniscan_sim.scene import box_at, generate_single
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_workcell import make_workcell, shared_gripper

STD = (0.06, 0.04, 0.03)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def slot_world(cfg, yaw=0.0, dx=0.0, dy=0.0, **kwargs):
    slot = cfg.scan_slot.center
    world = SimWorld(cfg, [box_at(0, STD, slot[0] + dx, slot[1] + dy, yaw=yaw, **kwargs)])
    world.settle()
    return world, make_workcell(world)


# ---- 바르게 놓기 판정 ----


def test_judgement_accepts_box_in_slot(cfg):
    world, workcell = slot_world(cfg, yaw=math.radians(8), dx=0.008)
    judgement = workcell.scan_station.judge(0)
    assert judgement.success
    assert judgement.position_error == pytest.approx(0.008, abs=0.001)
    assert math.degrees(judgement.yaw_error) == pytest.approx(8, abs=0.5)


def test_judgement_accepts_half_turn(cfg):
    """바코드는 180도 돌려 놓아도 읽힌다고 본다(가정)."""
    world, workcell = slot_world(cfg, yaw=math.pi)
    assert workcell.scan_station.judge(0).success


@pytest.mark.parametrize(
    "kwargs, problem",
    [
        ({"yaw": math.radians(30)}, "yaw"),
        ({"dx": 0.025}, "position"),
        ({"barcode_face": "side"}, "normal"),
        ({"flipped": True}, "normal"),
    ],
)
def test_judgement_rejects(cfg, kwargs, problem):
    world, workcell = slot_world(cfg, **kwargs)
    judgement = workcell.scan_station.judge(0)
    assert not judgement.success
    assert problem in judgement.detail


def test_discharge_removes_box_from_view(cfg):
    world, workcell = slot_world(cfg)
    workcell.scan_station.discharge(0)
    assert workcell.perception.observe().boxes == ()


# ---- 집어서 놓기 ----


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_single_box_is_picked_and_placed(cfg, seed):
    world = SimWorld(cfg, generate_single(cfg, seed))
    world.settle()
    workcell = make_workcell(world)
    box = workcell.perception.observe().boxes[0]
    assert box.graspable and workcell.picker.can_pick(box)
    result = workcell.picker.pick_and_place(box, workcell.scan_target)
    assert result.status == "placed"
    world.settle()
    judgement = workcell.scan_station.judge(0)
    assert judgement.success, judgement
    arm = world.arms["arm2"]
    assert np.abs(arm.joint_positions() - arm.home).max() < 0.05  # 대기 자세로 돌아왔다
    world.close()


def test_phantom_box_gives_grasp_failure(cfg):
    """박스가 없는 자리를 집으면 집기 실패로 돌아온다."""
    world = SimWorld(cfg, [box_at(0, STD, -0.05, 0.0)])
    world.settle()
    workcell = make_workcell(world)
    box = workcell.perception.observe().boxes[0]
    phantom = dataclasses.replace(box, position=(0.05, 0.0, box.position[2]))
    result = workcell.picker.pick_and_place(phantom, workcell.scan_target)
    assert result.status == "grasp_failed"
    assert np.linalg.norm(world.box_pos(0)[:2] - np.array([-0.05, 0.0])) < 0.005
    world.close()


def test_double_pick_is_detected_and_put_down(cfg):
    """두 박스를 한 덩어리로 잘못 보고 집으면 이중 집기로 판정하고 내려놓는다."""
    narrow = (0.05, 0.02, 0.03)
    world = SimWorld(cfg, [box_at(0, narrow, 0.0, -0.0102), box_at(1, narrow, 0.0, 0.0102)])
    world.settle()
    workcell = make_workcell(world)
    box = workcell.perception.observe().by_id(0)
    merged = dataclasses.replace(
        box, position=(0.0, 0.0, box.position[2]), size=(0.05, 0.0404, 0.03), grasp_yaw=math.pi / 2, grasp_width=0.0404
    )
    result = workcell.picker.pick_and_place(merged, workcell.scan_target)
    assert result.status == "double_pick"
    assert result.extra_ids == (1,)
    world.settle()
    for box_id in (0, 1):  # 둘 다 작업면에 내려져 있다
        assert world.box_pos(box_id)[2] < 0.03 and world.on_surface(box_id)
        assert abs(world.box_pos(box_id)[0]) < 0.03
    world.close()


def test_box_beyond_arm_range_cannot_be_picked(cfg):
    world = SimWorld(cfg, [box_at(0, STD, 0.0, cfg.arms.arm2.tool_y_range[0] - 0.035, yaw=0.0)])
    world.settle()
    workcell = make_workcell(world)
    box = workcell.perception.observe().boxes[0]
    # 길이 방향이 x이므로 폭 방향(y)으로 집는다. 어느 쪽 손가락을 대도 건너편 한계를 넘는다.
    assert not workcell.picker.can_pick(box)
    assert workcell.picker.pick_and_place(box, workcell.scan_target).status == "unreachable"
    world.close()


def test_picker_chooses_grasp_for_ungraspable_observation(cfg):
    """인지가 파지 불가로 본 박스도 (밀지 않고 바로 집기 조건에서) 집는 방향을 정할 수 있다."""
    world = SimWorld(cfg, [box_at(0, STD, 0.0, 0.0, yaw=0.3)])
    workcell = make_workcell(world)
    box = dataclasses.replace(workcell.perception.observe().boxes[0], graspable=False, grasp_yaw=None, grasp_width=None)
    choice = workcell.picker.choose_grasp(box)
    assert choice.width == pytest.approx(STD[1])
    assert abs(math.sin(choice.yaw - (0.3 + math.pi / 2))) < 1e-6
    world.close()


# ---- 그리퍼 형상 ----


def test_gripper_opening_table():
    gripper = shared_gripper()
    assert np.all(np.diff(gripper.gaps) > 0)
    assert gripper.gap_for_angle(gripper.closed_angle) < 0.003
    narrow, wide = gripper.angle_to_clear(0.03, 0.025), gripper.angle_to_clear(0.06, 0.025)
    assert narrow < wide
    # 손가락이 비스듬히 벌어지므로, 깊이까지 감싸려면 끝 간격은 물체 폭보다 넉넉히 커야 한다
    assert gripper.gap_for_angle(wide) > 0.06 + 0.005
    assert gripper.angle_to_clear(0.20, 0.025) is None
