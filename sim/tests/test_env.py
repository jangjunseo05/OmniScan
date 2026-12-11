"""M0: SO-101 모델이 지시서에 적힌 구성으로 불러지는지 확인한다."""

import mujoco

from omniscan_sim.paths import require_so101

EXPECTED = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def test_so101_joints_and_actuators():
    model = mujoco.MjModel.from_xml_path(str(require_so101()))
    assert [model.joint(i).name for i in range(model.njnt)] == EXPECTED
    assert [model.actuator(i).name for i in range(model.nu)] == EXPECTED
    assert model.opt.timestep == 0.002
    for name in ("baseframe", "gripperframe"):
        assert model.site(name).id >= 0
