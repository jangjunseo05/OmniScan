"""M2: 더미를 만들어 인지 결과를 출력하고, 영상과 결과를 함께 저장한다.

저장물은 나중에 실제 세그멘테이션 모델의 학습·검증 자료로 쓴다.
사용법: 레포 루트에서 `python sim/scripts/perceive.py [--density medium] [--seeds 0 1 2]`
"""

from __future__ import annotations

import argparse
import math
import sys

import _bootstrap  # noqa: F401

import numpy as np

from omniscan_sim.config import load_config
from omniscan_sim.paths import REPO_DIR, out_dir
from omniscan_sim.perception_gt import TIMING_NOTE, GroundTruthPerception
from omniscan_sim.scene import DENSITY_LEVELS
from omniscan_sim.sim_backend import SimWorld


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--density", nargs="+", default=list(DENSITY_LEVELS), choices=DENSITY_LEVELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--quiet", action="store_true", help="박스별 표를 출력하지 않는다")
    args = parser.parse_args()
    cfg = load_config()
    folder = out_dir("perception")

    for density in args.density:
        times, graspable, occlusion = [], [], []
        for seed in args.seeds:
            with SimWorld.from_density(cfg, density, seed) as world:
                world.settle()
                perception = GroundTruthPerception(world)
                perception.observe()  # 첫 호출은 렌더러 준비 시간이 섞이므로 버린다
                obs = perception.observe()
                perception.save(folder, obs, tag=f"{density}_seed{seed}")
            times.append(obs.compute_ms)
            graspable.append(len(obs.graspable))
            occlusion.append(float(np.mean([b.occlusion_ratio for b in obs.boxes])))
            if not args.quiet:
                print(f"[{density}] 시드 {seed}")
                print("  id  가려짐  파지  바코드면   기울기  집는폭   사유")
                for box in obs.boxes:
                    width = f"{box.grasp_width * 1000:5.1f}mm" if box.grasp_width else "   -   "
                    print(
                        f"  {box.id:<3d} {box.occlusion_ratio:5.2f}   {'가능' if box.graspable else '불가'}  "
                        f"{box.barcode_face.value:<9s} {math.degrees(box.tilt):5.1f}°  {width}  {box.reason}"
                    )
        print(
            f"[{density}] 시드 {len(args.seeds)}개: 파지 가능 박스 평균 {np.mean(graspable):.2f}개, "
            f"평균 가려짐 비율 {np.mean(occlusion):.3f}, 인지 계산 평균 {np.mean(times):.1f}ms"
        )
    print(f"\n저장 위치: {folder.relative_to(REPO_DIR).as_posix()}/ (컬러, 뎁스, 세그멘테이션, 인지 결과 JSON)")
    print(f"주의: {TIMING_NOTE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
