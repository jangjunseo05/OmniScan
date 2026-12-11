"""M2: 손으로 만든 확인용 장면에서 가려짐 비율과 파지 가능 여부가 기대와 맞는지 확인한다."""

import json
import math

import pytest

from omniscan_sim.config import load_config
from omniscan_sim.interfaces import BarcodeFace
from omniscan_sim.perception_gt import GroundTruthPerception
from omniscan_sim.scene import box_at
from omniscan_sim.sim_backend import SimWorld

STD = (0.06, 0.04, 0.03)
CX = 0.05  # 카메라 바로 아래 근처에 장면을 둔다


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def observe(cfg, boxes):
    world = SimWorld(cfg, boxes)
    assert world.settle() >= 0
    perception = GroundTruthPerception(world)
    return world, perception, perception.observe()


def test_separated_boxes_are_visible_and_graspable(cfg):
    """장면 1: 떨어진 박스."""
    world, _, obs = observe(cfg, [box_at(0, STD, CX - 0.06, 0.0, yaw=0.4), box_at(1, STD, CX + 0.05, 0.02, yaw=-1.0)])
    for box in obs.boxes:
        assert box.occlusion_ratio < 0.02
        assert box.graspable and box.reason == ""
        assert box.barcode_face is BarcodeFace.TOP
        assert not box.has_box_on_top
        assert box.grasp_width == pytest.approx(STD[1], abs=1e-6)  # 좁은 쪽을 집는다
        assert abs(math.sin(box.grasp_yaw - (box.yaw + math.pi / 2))) < 1e-6
    world.close()


def test_half_covered_box(cfg):
    """장면 2: 절반 가려진 박스. 나란한 두 박스 위에 한 박스가 걸쳐 있다."""
    boxes = [
        box_at(0, STD, CX - 0.0305, 0.0),
        box_at(1, STD, CX + 0.0305, 0.0),
        box_at(2, STD, CX, 0.0, z_bottom=STD[2] + 0.001),
    ]
    world, _, obs = observe(cfg, boxes)
    for lower in (obs.by_id(0), obs.by_id(1)):
        assert 0.40 < lower.occlusion_ratio < 0.62
        assert not lower.graspable
        assert lower.has_box_on_top
        assert lower.reason == "occluded"
    top = obs.by_id(2)
    assert top.occlusion_ratio < 0.02
    assert top.graspable
    assert top.barcode_face is BarcodeFace.TOP
    world.close()


def test_buried_box(cfg):
    """장면 3: 완전히 깔린 박스. 작은 박스 위에 큰 박스가 올라가 있다."""
    boxes = [box_at(0, (0.045, 0.030, 0.03), CX, 0.0), box_at(1, (0.078, 0.052, 0.03), CX, 0.0, z_bottom=0.031)]
    world, _, obs = observe(cfg, boxes)
    buried, top = obs.by_id(0), obs.by_id(1)
    assert buried.occlusion_ratio > 0.97
    assert not buried.graspable
    assert buried.barcode_face is BarcodeFace.OCCLUDED
    assert top.graspable and top.occlusion_ratio < 0.02
    world.close()


def test_tightly_packed_row_is_blocked(cfg):
    """옆면이 붙은 박스는 보이더라도 손가락이 들어갈 틈이 없어 파지 불가다."""
    long_box = (0.075, 0.04, 0.03)  # 길이 방향은 그리퍼보다 넓다
    boxes = [box_at(i, long_box, CX, (i - 1) * 0.0406) for i in range(3)]
    world, _, obs = observe(cfg, boxes)
    for box in obs.boxes:
        assert box.occlusion_ratio < 0.1
        assert not box.graspable
        assert box.reason == "blocked"
    world.close()


def test_wide_box_is_not_graspable(cfg):
    wide = (0.078, 0.070, 0.03)
    assert min(wide[:2]) > cfg.grasp.max_width
    world, _, obs = observe(cfg, [box_at(0, wide, CX, 0.0)])
    assert not obs.boxes[0].graspable and obs.boxes[0].reason == "too_wide"
    world.close()


def test_barcode_face_states(cfg):
    boxes = [
        box_at(0, STD, CX - 0.08, 0.0, barcode_face="top"),
        box_at(1, STD, CX, 0.0, barcode_face="side"),
        box_at(2, STD, CX + 0.08, 0.0, barcode_face="top", flipped=True),
    ]
    world, _, obs = observe(cfg, boxes)
    assert obs.by_id(0).barcode_face is BarcodeFace.TOP
    assert obs.by_id(1).barcode_face is BarcodeFace.SIDE
    assert obs.by_id(2).barcode_face is BarcodeFace.BOTTOM
    world.close()


def test_box_lying_on_its_side_reports_effective_size(cfg):
    """옆으로 누운 박스는 위를 향한 면을 기준으로 길이·폭·높이를 낸다."""
    spec = box_at(0, STD, CX, 0.0)
    half = math.sqrt(0.5)
    lying = type(spec)(id=0, size=STD, mass=0.06, pos=(CX, 0.0, STD[1] / 2 + 0.001), quat=(half, half, 0.0, 0.0))
    world, _, obs = observe(cfg, [lying])
    box = obs.boxes[0]
    assert box.size[2] == pytest.approx(STD[1])  # 폭이 높이가 됐다
    assert box.barcode_face is BarcodeFace.SIDE
    assert box.tilt < math.radians(2)
    world.close()


def test_observation_is_timed_and_saved(cfg, tmp_path):
    world, perception, obs = observe(cfg, [box_at(0, STD, CX, 0.0)])
    assert obs.compute_ms > 0
    path = perception.save(tmp_path, obs, tag="t")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert "Jetson" in record["note"]
    assert set(record["boxes"][0]) >= {"id", "position", "yaw", "occlusion_ratio", "graspable", "barcode_face"}
    for suffix in ("rgb", "depth", "seg"):
        assert (tmp_path / f"t_{suffix}.png").exists()
    world.close()
