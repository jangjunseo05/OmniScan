"""M0 환경 확인: SO-101 모델을 불러 관절·구동기 이름을 출력하고 이미지 한 장을 저장한다.

사용법: 레포 루트에서 `python sim/scripts/check_env.py`
"""

from __future__ import annotations

import platform
import sys

import _bootstrap  # noqa: F401

import mujoco
import numpy as np
from PIL import Image

from omniscan_sim.paths import REPO_DIR, out_dir, require_so101


def main() -> int:
    print(f"OS: {platform.system()} {platform.release()}")
    print(f"Python: {platform.python_version()}")
    print(f"mujoco: {mujoco.__version__}, numpy: {np.__version__}")

    arm_xml = require_so101()
    spec = mujoco.MjSpec.from_file(str(arm_xml))
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05], rgba=[0.9, 0.9, 0.9, 1], name="floor"
    )
    spec.worldbody.add_light(pos=[0, 0, 2])
    spec.worldbody.add_camera(
        name="check", pos=[0.75, -0.6, 0.5], xyaxes=[0.62, 0.78, 0, -0.33, 0.26, 0.9]
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    joints = [model.joint(i).name for i in range(model.njnt)]
    actuators = [model.actuator(i).name for i in range(model.nu)]
    print(f"관절 ({len(joints)}개): {', '.join(joints)}")
    print(f"구동기 ({len(actuators)}개): {', '.join(actuators)}")
    print(f"시간 간격: {model.opt.timestep}초, 로봇 질량: {model.body_mass.sum():.3f}kg")
    tip = data.site("gripperframe").xpos
    print(f"영 자세에서 그리퍼 끝: 앞 {tip[0]:.3f}m, 옆 {tip[1]:.3f}m, 높이 {tip[2]:.3f}m")

    with mujoco.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera="check")
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera="check")
        depth = renderer.render()
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="check")
        seg = renderer.render()

    path = out_dir() / "check_env.png"
    Image.fromarray(rgb).save(path)
    print(f"컬러 {rgb.shape}, 뎁스 {depth.shape}, 세그멘테이션 {seg.shape}")
    print(f"이미지 저장: {path.relative_to(REPO_DIR).as_posix()}")

    ok = len(joints) == 6 and len(actuators) == 6 and rgb.std() > 1.0
    print("환경 확인 통과" if ok else "환경 확인 실패")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
