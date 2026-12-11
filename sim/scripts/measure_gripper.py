"""M4: 그리퍼가 벌어지는 폭을 모델에서 재고, 집을 수 있는 박스 폭의 범위를 시험한다.

1) 관절각별 손가락 간격(끝, 그리고 깊이 2.5cm까지 감쌀 때의 가장 좁은 곳)을 출력한다.
2) 폭을 바꿔 가며 박스 하나를 집어 스캔 슬롯에 놓아 보고 결과를 출력한다.
사용법: 레포 루트에서 `python sim/scripts/measure_gripper.py`
"""

from __future__ import annotations

import math
import sys

import _bootstrap  # noqa: F401

import numpy as np

from omniscan_sim.config import load_config
from omniscan_sim.scene import box_at
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_workcell import make_workcell, shared_gripper


def trial(cfg, width: float, height: float = 0.03) -> str:
    """폭 `width`인 박스를 폭 방향으로 집어 슬롯에 놓는다. 길이는 그리퍼보다 넓게 둔다."""
    spec = box_at(0, (0.09, width, height), 0.0, 0.0, yaw=0.3)
    with SimWorld(cfg, [spec]) as world:
        world.settle()
        workcell = make_workcell(world)
        box = workcell.perception.observe().boxes[0]
        if not workcell.picker.can_pick(box):
            return "경로 없음(그리퍼가 감싸지 못함)"
        result = workcell.picker.pick_and_place(box, workcell.scan_target)
        if result.status != "placed":
            return f"실패: {result.status}"
        world.settle()
        judgement = workcell.scan_station.judge(0)
        return "성공" if judgement.success else f"놓았으나 기준 밖({judgement.detail})"


def main() -> int:
    gripper = shared_gripper()
    depth = 0.025
    print("그리퍼 관절각과 손가락 간격 (모델의 메시에서 잰 값)")
    print("  관절각(deg)  끝 간격(mm)  깊이 2.5cm까지 감쌀 때 가장 좁은 간격(mm)")
    clear = gripper._clear_gaps(depth)
    for angle in (-10, 0, 10, 20, 30, 40, 50, 60, 70):
        rad = math.radians(angle)
        if rad > gripper.angles[-1]:
            break
        print(f"  {angle:8d}  {gripper.gap_for_angle(rad) * 1000:10.1f}  {float(np.interp(rad, gripper.angles, clear)) * 1000:14.1f}")
    print(f"  끝 간격이 가장 큰 각도: {math.degrees(gripper.angles[-1]):.0f}°, 그때 끝 간격 {gripper.gaps[-1] * 1000:.1f}mm")
    for d in (0.012, 0.025):
        print(f"  깊이 {d * 1000:.0f}mm까지 감쌀 수 있는 최대 폭: {gripper.max_clear_width(d) * 1000:.1f}mm (여유 포함 전)")

    # 폭 제한을 풀고 실제로 집히는 범위를 본다.
    cfg = load_config(overrides={"grasp": {"min_width": 0.002, "max_width": 0.2}})
    print("\n폭별 집어서 놓기 시험 (박스 높이 30mm, 60g, 폭 방향으로 집음)")
    results = {}
    for width_mm in (8, 12, 16, 20, 30, 40, 50, 60, 65, 70, 75, 80, 85, 90):
        results[width_mm] = trial(cfg, width_mm / 1000.0)
        print(f"  폭 {width_mm:3d}mm: {results[width_mm]}")
    ok = [w for w, r in results.items() if r == "성공"]
    if ok:
        print(f"\n시험한 폭 가운데 성공한 범위: {min(ok)}~{max(ok)}mm")
    default = load_config().grasp
    print(f"설정의 파지 가능 폭: {default.min_width * 1000:.0f}~{default.max_width * 1000:.0f}mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
