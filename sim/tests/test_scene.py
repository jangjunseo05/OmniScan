"""M1: 더미 생성의 재현성과 안정성."""

import numpy as np
import pytest

from omniscan_sim.config import load_config
from omniscan_sim.geometry import rects_overlap
from omniscan_sim.scene import DENSITY_LEVELS, generate_pile
from omniscan_sim.sim_backend import SimWorld


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def settled(cfg, density, seed):
    world = SimWorld.from_density(cfg, density, seed)
    settle_time = world.settle()
    return world, settle_time


@pytest.mark.parametrize("density", DENSITY_LEVELS)
def test_same_seed_gives_same_pile(cfg, density):
    first, _ = settled(cfg, density, 3)
    second, _ = settled(cfg, density, 3)
    assert np.array_equal(first.all_box_qpos(), second.all_box_qpos())


def test_different_seed_gives_different_pile(cfg):
    a = generate_pile(cfg, "medium", 0)
    b = generate_pile(cfg, "medium", 1)
    assert a[0].pos != b[0].pos


@pytest.mark.parametrize("density", DENSITY_LEVELS)
def test_pile_settles_on_surface(cfg, density):
    for seed in range(5):
        world, settle_time = settled(cfg, density, seed)
        assert settle_time >= 0, f"{density} 시드 {seed}: 박스가 멈추지 않았다"
        assert world.boxes_off_surface() == []
        assert len(world.box_ids) == cfg.density[density].count


def test_box_sizes_and_masses_within_spec(cfg):
    nominal = np.array(cfg.boxes.nominal_size)
    jitter = cfg.boxes.size_jitter
    for seed in range(10):
        for box in generate_pile(cfg, "high", seed):
            size = np.array(box.size)
            assert np.all(size >= nominal * (1 - jitter) - 1e-9) and np.all(size <= nominal * (1 + jitter) + 1e-9)
            assert cfg.boxes.mass_range[0] <= box.mass <= cfg.boxes.mass_range[1]


def test_low_density_boxes_are_separated(cfg):
    gap = cfg.density.low.min_gap
    for seed in range(10):
        boxes = generate_pile(cfg, "low", seed)
        for i, a in enumerate(boxes):
            for b in boxes[i + 1 :]:
                yaw_a = 2 * np.arctan2(a.quat[3], a.quat[0])
                yaw_b = 2 * np.arctan2(b.quat[3], b.quat[0])
                assert not rects_overlap(
                    a.pos[:2], np.array(a.size[:2]) / 2, yaw_a, b.pos[:2], np.array(b.size[:2]) / 2, yaw_b, margin=gap * 0.99
                )


def test_high_density_has_second_layer(cfg):
    for seed in range(5):
        world, _ = settled(cfg, "high", seed)
        heights = [world.box_pos(i)[2] for i in world.box_ids]
        assert sum(h > 0.035 for h in heights) >= 2, "2층에 올라간 박스가 있어야 한다"


def test_arms_at_home_stay_off_the_belt(cfg):
    """대기 자세의 팔이 작업면 위(카메라 시야)를 가리지 않는다."""
    world = SimWorld.from_density(cfg, "low", 0)
    seg = world.render_geom_ids(world.camera.name)
    arm_geoms = {
        g for g in range(world.model.ngeom) if world.model.geom(g).name.startswith(("arm1_", "arm2_")) or
        world.model.body(world.model.geom_bodyid[g]).name.startswith(("arm1_", "arm2_"))
    }
    points = world.camera.capture().to_points()
    sy = cfg.surface.y_range
    on_belt = (points[..., 1] > sy[0]) & (points[..., 1] < sy[1])
    visible_arm = np.isin(seg, list(arm_geoms)) & on_belt
    assert visible_arm.sum() == 0
    world.close()
