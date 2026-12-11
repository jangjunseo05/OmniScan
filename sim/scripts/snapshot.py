"""M1: 밀집도 수준별 더미를 만들어 물리가 안정된 뒤 상단 카메라 이미지를 저장한다.

같은 시드로 두 번 만들어 박스 자세가 일치하는지도 확인한다.
사용법: 레포 루트에서 `python sim/scripts/snapshot.py [--seed 0] [--density low medium high]`
"""

from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

import numpy as np
from PIL import Image

from omniscan_sim.config import load_config
from omniscan_sim.paths import REPO_DIR, out_dir
from omniscan_sim.scene import DENSITY_LEVELS
from omniscan_sim.sim_backend import SimWorld


def settled_state(cfg, density: str, seed: int, save_prefix: str | None = None):
    with SimWorld.from_density(cfg, density, seed) as world:
        settle_time = world.settle()
        state = world.all_box_qpos()
        off = world.boxes_off_surface()
        if save_prefix:
            folder = out_dir("snapshots")
            for camera in (world.camera.name, "overview"):
                path = folder / f"{save_prefix}_{camera}.png"
                Image.fromarray(world.render(camera)).save(path)
                print(f"  이미지 저장: {path.relative_to(REPO_DIR).as_posix()}")
        return state, settle_time, off


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--density", nargs="+", default=list(DENSITY_LEVELS), choices=DENSITY_LEVELS)
    args = parser.parse_args()
    cfg = load_config()

    ok = True
    for density in args.density:
        print(f"[{density}] 시드 {args.seed}")
        first, settle_time, off = settled_state(cfg, density, args.seed, f"{density}_seed{args.seed}")
        second, _, _ = settled_state(cfg, density, args.seed)
        same = bool(np.array_equal(first, second))
        print(f"  박스 {len(first)}개, 안정까지 {settle_time:.2f}초, 같은 시드 재현: {'일치' if same else '불일치'}")
        print(f"  작업면 밖으로 나간 박스: {len(off)}개")
        ok &= same and settle_time >= 0 and not off
    print("완료 기준 충족" if ok else "완료 기준 미충족")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
