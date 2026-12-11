"""M1: 두 팔의 도달 범위를 계산해 워크셀 배치가 성립하는지 확인한다.

도구 축을 아래로 둔 자세로 그리퍼 끝이 닿는지를 역기구학으로 따진다.
팔 받침 높이(작업면보다 베이스가 높은 정도)를 바꿔 가며 비교한다.
사용법: 레포 루트에서 `python sim/scripts/reach_analysis.py`
"""

from __future__ import annotations

import math
import sys

import _bootstrap  # noqa: F401

import numpy as np

from omniscan_sim.config import load_config
from omniscan_sim.ik import ArmKinematics, ArmMount

HEIGHTS = (0.01, 0.03, 0.06, 0.09, 0.12)  # 그리퍼 끝의 작업면 기준 높이


def grid(x_range, y_range, nx=7, ny=5):
    return [(x, y) for x in np.linspace(*x_range, nx) for y in np.linspace(*y_range, ny)]


def coverage(kin: ArmKinematics, mount: ArmMount, points, height: float) -> float:
    reached = sum(kin.solve(mount.to_base([x, y, height]), max_iter=80).success for x, y in points)
    return reached / len(points)


def main() -> int:
    cfg = load_config()
    kin = ArmKinematics()
    zone = grid(cfg.work_zone.x_range, cfg.work_zone.y_range)
    slot = cfg.scan_slot
    slot_points = grid(
        [slot.center[0] - 0.02, slot.center[0] + 0.02], [slot.center[1] - 0.02, slot.center[1] + 0.02], 3, 3
    )
    tray = cfg.isolation_tray
    tray_points = grid(
        [tray.center[0] - 0.02, tray.center[0] + 0.02], [tray.center[1] - 0.02, tray.center[1] + 0.02], 3, 3
    )
    configured = float(cfg.arms.arm1.base_pos[2])
    pedestals = sorted({0.0, configured, 0.10})

    print("도구 축을 아래로 둔 자세로 닿는 비율(%). 열은 그리퍼 끝의 작업면 기준 높이.")
    print("받침 높이 = 팔 베이스가 작업면보다 높은 정도.\n")
    header = "".join(f"{int(h * 100):>6d}cm" for h in HEIGHTS)
    ok = True
    for pedestal in pedestals:
        mark = " (설정값)" if math.isclose(pedestal, configured) else ""
        print(f"받침 높이 {pedestal * 100:.0f}cm{mark}")
        print(f"  {'':<22}{header}")
        rows = []
        for arm, label, points in (
            ("arm1", "Arm 1 → 작업 구역", zone),
            ("arm2", "Arm 2 → 작업 구역", zone),
            ("arm2", "Arm 2 → 스캔 슬롯", slot_points),
            ("arm2", "Arm 2 → 격리 트레이", tray_points),
            ("arm1", "Arm 1 → 스캔 슬롯", slot_points),
        ):
            arm_cfg = cfg.arms[arm]
            base = (float(arm_cfg.base_pos[0]), float(arm_cfg.base_pos[1]), pedestal)
            mount = ArmMount(base, math.radians(float(arm_cfg.base_yaw)))
            values = [coverage(kin, mount, points, h) for h in HEIGHTS]
            rows.append((label, values))
            print(f"  {label:<20}" + "".join(f"{v * 100:>8.0f}" for v in values))
        if math.isclose(pedestal, configured):
            # 배치 조건: 낮은 높이(밀기·집기)에서 두 팔이 작업 구역 전체에, Arm 2가 슬롯과 트레이에 닿는다.
            ok = all(rows[i][1][0] == 1.0 and rows[i][1][1] == 1.0 for i in range(4))
        print()
    print("설정한 배치의 도달 조건: " + ("충족" if ok else "미충족"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
