"""M3: 밀어서 드러내기. 밀기 전·후의 파지 가능 박스 수와 밀기 횟수를 정책별로 잰다.

사용법: 레포 루트에서
  python sim/scripts/run_push.py                      # 밀집도 중간, 시드 0~19, 규칙 기반과 무작위 비교
  python sim/scripts/run_push.py --until all          # 모든 박스가 파지 가능해질 때까지
  python sim/scripts/run_push.py --density high --seeds 5
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

import _bootstrap  # noqa: F401

import numpy as np
from PIL import Image

from omniscan_sim.config import load_config
from omniscan_sim.paths import REPO_DIR, out_dir
from omniscan_sim.push_policy import make_policy
from omniscan_sim.scene import DENSITY_LEVELS
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_workcell import make_workcell
from omniscan_sim.task import reveal_by_pushing


def run_one(cfg, density: str, seed: int, policy_name: str, until: str, max_pushes: int, image_prefix: str | None = None) -> dict:
    with SimWorld.from_density(cfg, density, seed) as world:
        world.settle()
        workcell = make_workcell(world)
        if image_prefix:
            Image.fromarray(world.render(world.camera.name)).save(f"{image_prefix}_before.png")
        started = world.clock.now()
        result = reveal_by_pushing(workcell, make_policy(policy_name, cfg, seed), max_pushes, until=until)
        if image_prefix:
            Image.fromarray(world.render(world.camera.name)).save(f"{image_prefix}_after.png")
        return {
            "density": density,
            "seed": seed,
            "policy": policy_name,
            "until": until,
            "boxes": result.boxes_before,
            "graspable_before": result.graspable_before,
            "graspable_after": result.graspable_after,
            "pushes": result.push_count,
            "stop_reason": result.stop_reason,
            "fallen": result.fallen,
            "sim_time": round(world.clock.now() - started, 3),
            "push_log": [asdict(p) for p in result.pushes],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--density", default="medium", choices=DENSITY_LEVELS)
    parser.add_argument("--seeds", type=int, default=20, help="시드 개수 (0부터)")
    parser.add_argument("--policies", nargs="+", default=["rule", "random"], choices=["rule", "random"])
    parser.add_argument("--until", default="first", choices=["first", "all"])
    parser.add_argument("--max-pushes", type=int, default=None)
    parser.add_argument("--images", type=int, default=0, help="앞에서부터 이 개수의 시드는 밀기 전·후 이미지를 저장")
    args = parser.parse_args()
    cfg = load_config()
    max_pushes = args.max_pushes or int(cfg.push.max_pushes)
    folder = out_dir("push")
    log_path = folder / f"push_{args.density}_{args.until}.jsonl"

    rows = []
    with open(log_path, "w", encoding="utf-8") as log:
        for policy in args.policies:
            for seed in range(args.seeds):
                prefix = str(folder / f"{args.density}_{policy}_seed{seed}") if seed < args.images else None
                row = run_one(cfg, args.density, seed, policy, args.until, max_pushes, prefix)
                rows.append(row)
                log.write(json.dumps(row, ensure_ascii=False) + "\n")

    goal = "파지 가능한 박스가 하나 생길 때까지" if args.until == "first" else "모든 박스가 파지 가능해질 때까지"
    print(f"밀집도 {args.density}, 시드 {args.seeds}개, {goal} (최대 {max_pushes}회)")
    print("정책     밀기 전 파지 가능  밀기 후 파지 가능  평균 밀기 횟수  밀기가 필요했던 시드의 평균  목표 달성  떨어진 박스")
    ok = True
    for policy in args.policies:
        sel = [r for r in rows if r["policy"] == policy]
        before = np.mean([r["graspable_before"] for r in sel])
        after = np.mean([r["graspable_after"] for r in sel])
        pushes = np.mean([r["pushes"] for r in sel])
        needed = [r["pushes"] for r in sel if r["pushes"] > 0]
        reached = sum(r["stop_reason"] == "graspable" for r in sel)
        fallen = sum(r["fallen"] for r in sel)
        print(
            f"{policy:<8s} {before:10.2f}개 {after:14.2f}개 {pushes:13.2f}회 "
            f"{(np.mean(needed) if needed else 0):18.2f}회 ({len(needed)}개) {reached:5d}/{len(sel)} {fallen:8d}개"
        )
        ok &= after > before
    print(f"\n건별 로그: {log_path.relative_to(REPO_DIR).as_posix()}")
    print("밀기 후 파지 가능 박스 수 증가: " + ("확인" if ok else "확인되지 않음"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
