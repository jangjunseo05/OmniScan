"""M4: 드러난 단일 박스(바코드 상면, 무작위 위치·회전)를 집어 스캔 슬롯에 놓고 성공률을 낸다.

실패는 종류별로 센다: 닿지 않음, 집기 실패, 놓친 뒤 떨어뜨림, 위치·방향 오차.
사용법: 레포 루트에서
  python sim/scripts/run_pick.py [--seeds 20] [--images 3]
  python sim/scripts/run_pick.py --noise-sweep     # 인지 오차를 넣어 민감도를 본다
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys

import _bootstrap  # noqa: F401

import numpy as np
from PIL import Image

from omniscan_sim.config import load_config
from omniscan_sim.paths import REPO_DIR, out_dir
from omniscan_sim.scene import generate_single
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_workcell import make_workcell

FAILURE_LABELS = {
    "not_graspable": "인지가 파지 불가로 판정",
    "unreachable": "닿지 않음(경로 없음)",
    "grasp_failed": "집기 실패",
    "double_pick": "두 개를 함께 집음",
    "dropped": "놓친 뒤 떨어뜨림",
    "misplaced": "위치·방향 오차",
}


def add_noise(box, rng, pos_sigma: float, yaw_sigma: float):
    """인지 결과에 위치·회전 오차를 넣는다. 실제 인지가 정답과 어긋나는 경우를 흉내 낸다."""
    dx, dy = rng.normal(0.0, pos_sigma, size=2)
    dyaw = float(rng.normal(0.0, yaw_sigma))
    return dataclasses.replace(
        box,
        position=(box.position[0] + float(dx), box.position[1] + float(dy), box.position[2]),
        yaw=box.yaw + dyaw,
        grasp_yaw=None if box.grasp_yaw is None else box.grasp_yaw + dyaw,
    )


def run_one(cfg, seed: int, image_prefix: str | None = None, pos_sigma: float = 0.0, yaw_sigma: float = 0.0) -> dict:
    with SimWorld(cfg, generate_single(cfg, seed)) as world:
        world.settle()
        workcell = make_workcell(world)
        box = workcell.perception.observe().boxes[0]
        if pos_sigma or yaw_sigma:
            box = add_noise(box, np.random.default_rng([202, seed]), pos_sigma, yaw_sigma)
        row = {
            "seed": seed,
            "position": [round(v, 4) for v in box.position],
            "yaw_deg": round(math.degrees(box.yaw), 1),
            "size": [round(v, 4) for v in box.size],
            "grasp_width": box.grasp_width,
        }
        if not box.graspable:
            return {**row, "outcome": "not_graspable", "detail": box.reason, "success": False}
        result = workcell.picker.pick_and_place(box, workcell.scan_target)
        row["sim_time"] = round(result.duration, 3)
        if image_prefix:
            Image.fromarray(world.render(world.camera.name)).save(f"{image_prefix}_after.png")
        if result.status != "placed":
            return {**row, "outcome": result.status, "detail": result.detail, "success": False}
        world.settle()
        judgement = workcell.scan_station.judge(box.id)
        row.update(
            normal_error_deg=round(math.degrees(judgement.normal_error), 2),
            position_error_mm=round(judgement.position_error * 1000, 2),
            yaw_error_deg=round(math.degrees(judgement.yaw_error), 2),
        )
        outcome = "success" if judgement.success else "misplaced"
        return {**row, "outcome": outcome, "detail": judgement.detail, "success": judgement.success}


def noise_sweep(cfg, seeds: int) -> int:
    print(f"인지 오차에 대한 민감도 (시드 {seeds}개씩). 오차는 평균 0인 정규분포의 표준편차다.")
    print("  위치 오차  회전 오차   성공률   집기 실패  떨어뜨림  위치·방향 오차  닿지 않음")
    for pos_mm, yaw_deg in ((0, 0), (2, 3), (4, 6), (6, 10), (10, 15)):
        rows = [run_one(cfg, seed, None, pos_mm / 1000.0, math.radians(yaw_deg)) for seed in range(seeds)]
        count = lambda key: sum(r["outcome"] == key for r in rows)  # noqa: E731
        print(
            f"  {pos_mm:5d}mm   {yaw_deg:5d}°   {100 * sum(r['success'] for r in rows) / len(rows):5.0f}%"
            f"   {count('grasp_failed'):6d}   {count('dropped'):6d}   {count('misplaced'):10d}   {count('unreachable'):8d}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--images", type=int, default=0)
    parser.add_argument("--noise-sweep", action="store_true", help="인지 오차 크기를 바꿔 가며 성공률을 본다")
    args = parser.parse_args()
    cfg = load_config()
    if args.noise_sweep:
        return noise_sweep(cfg, args.seeds)
    folder = out_dir("pick")
    log_path = folder / "pick_single.jsonl"
    rows = []
    with open(log_path, "w", encoding="utf-8") as log:
        for seed in range(args.seeds):
            prefix = str(folder / f"single_seed{seed}") if seed < args.images else None
            row = run_one(cfg, seed, prefix)
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")

    success = sum(r["success"] for r in rows)
    print(f"드러난 단일 박스 집어서 바르게 놓기: 시드 {len(rows)}개 중 {success}개 성공 ({100 * success / len(rows):.0f}%)")
    print("실패 종류")
    for key, label in FAILURE_LABELS.items():
        seeds = [r["seed"] for r in rows if r["outcome"] == key]
        print(f"  {label:<22s} {len(seeds)}건" + (f"  시드 {seeds}" if seeds else ""))
    placed = [r for r in rows if "position_error_mm" in r]
    if placed:
        print(
            f"놓은 {len(placed)}건의 오차: 위치 평균 {np.mean([r['position_error_mm'] for r in placed]):.1f}mm "
            f"(최대 {max(r['position_error_mm'] for r in placed):.1f}mm), "
            f"회전 평균 {np.mean([r['yaw_error_deg'] for r in placed]):.1f}° "
            f"(최대 {max(r['yaw_error_deg'] for r in placed):.1f}°)"
        )
        print(f"한 건의 평균 시뮬레이션 시간: {np.mean([r['sim_time'] for r in placed]):.1f}초")
    print(f"건별 로그: {log_path.relative_to(REPO_DIR).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
