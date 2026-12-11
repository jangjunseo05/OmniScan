"""M5: 시뮬레이션에서 더미 하나를 끝까지 처리하기."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from omniscan_sim.config import load_config  # noqa: E402
from omniscan_sim.push_policy import make_policy  # noqa: E402
from omniscan_sim.scene import box_at  # noqa: E402
from omniscan_sim.sim_backend import SimWorld  # noqa: E402
from omniscan_sim.sim_workcell import make_workcell, shared_gripper  # noqa: E402
from omniscan_sim.task import ISOLATED_TRAY, MODE_DIRECT, MODE_PUSH, SCANNED, TaskParams, process_pile  # noqa: E402

from run_episode import parse_overrides, run_pile  # noqa: E402

STD = (0.06, 0.04, 0.03)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def run(cfg, boxes, mode):
    with SimWorld(cfg, boxes) as world:
        world.settle()
        workcell = make_workcell(world)
        result = process_pile(workcell, make_policy("rule", cfg), TaskParams.from_config(cfg), mode)
        return result, sorted(world.removed)


def test_separated_boxes_are_all_scanned(cfg):
    boxes = [box_at(0, STD, -0.06, 0.03, yaw=0.4), box_at(1, STD, 0.04, -0.02, yaw=1.9)]
    result, removed = run(cfg, boxes, MODE_DIRECT)
    assert [item.outcome for item in result.items] == [SCANNED, SCANNED]
    assert removed == [0, 1] and result.pushes == 0
    assert all(item.pick_attempts == 1 and item.position_error < 0.015 for item in result.items)


def test_packed_pair_needs_pushing(cfg):
    """길이가 그리퍼보다 넓은 두 박스가 옆면을 맞대면 둘 다 손가락 틈이 없다. 밀어서 어긋나게 한 뒤에는 집힌다."""
    long = (0.075, 0.04, 0.03)
    boxes = [box_at(0, long, 0.0, -0.0203), box_at(1, long, 0.0, 0.0203)]
    pushed, removed = run(cfg, boxes, MODE_PUSH)
    assert [item.outcome for item in pushed.items] == [SCANNED, SCANNED] and removed == [0, 1]
    assert pushed.pushes >= 1 and pushed.push_rounds >= 1
    assert all(item.forced_attempts == 0 for item in pushed.items)
    assert not any(item.initial_graspable for item in pushed.items)


def test_side_barcode_box_goes_to_tray(cfg):
    result, removed = run(cfg, [box_at(0, STD, 0.0, 0.0, barcode_face="side")], MODE_PUSH)
    assert result.items[0].outcome == ISOLATED_TRAY and result.items[0].reason == "barcode_side"
    assert removed == [0]


def test_upper_layer_box_is_not_knocked_when_arm_leaves_home(cfg):
    """2층에 놓인 박스를 집으러 갈 때 팔이 지나가며 건드리지 않는다."""
    boxes = [box_at(0, (0.07, 0.05, 0.035), 0.0, 0.04), box_at(1, (0.05, 0.035, 0.03), 0.0, 0.04, z_bottom=0.036)]
    result, _ = run(cfg, boxes, MODE_PUSH)
    assert [item.outcome for item in result.items] == [SCANNED, SCANNED]
    assert [item.pick_attempts for item in result.items] == [1, 1]
    assert result.items[1].order == 0  # 위의 박스부터


def test_same_seed_gives_same_result(cfg):
    first = run_pile(cfg, "medium", 1, "push")
    shared_gripper().angle_to_clear(0.0431, 0.0213)  # 다른 계산이 사이에 끼어도 결과가 달라지지 않아야 한다
    second = run_pile(cfg, "medium", 1, "push")
    assert first.items == second.items and first.events == second.events


def test_gripper_table_does_not_depend_on_call_order():
    gripper = shared_gripper()
    a = gripper.angle_to_clear(0.05, 0.0204)
    gripper._clear_cache.clear()
    gripper.angle_to_clear(0.05, 0.0196)
    assert gripper.angle_to_clear(0.05, 0.0204) == a


def test_parse_overrides():
    assert parse_overrides(["surface.friction=0.5", "task.max_attempts=2"]) == {"surface": {"friction": 0.5}, "task": {"max_attempts": 2}}
