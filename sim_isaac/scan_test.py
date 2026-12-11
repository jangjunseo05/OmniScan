"""스캔 슬롯에 박스가 비뚤게 놓여도 바코드가 읽히는지 시험 (창 없이 실행).

실행: C:\\isaacsim\\python.bat sim_isaac\\scan_test.py

스캔 카메라는 팔과 부딪히지 않게 비스듬히 달려 있어서 바코드가 찌그러져 보인다.
카메라 위치를 알고 있으므로, 박스 윗면을 바로 위에서 본 모양으로 편 뒤 읽는다.
"""

from __future__ import annotations

import math
import sys

if "--headless" not in sys.argv:
    sys.argv.append("--headless")  # workcell_scene을 불러오는 순간 Isaac Sim이 켜진다
import workcell_scene as ws
import cv2
import numpy as np
import yaml
from box_model import ean13

PX_PER_MM = 8  # 편 영상의 해상도. 원본(1mm에 약 6.6픽셀)보다 조금 높게
HALF_MM = 55  # 슬롯 중심에서 펼 범위. 80x40 박스가 어떤 각도로 놓여도 들어온다
# 막대가 카메라 쪽으로 뻗은 방향에서 벗어난 각도 (deg)
OFF_ANGLES = (0, 11, 26, 41, 56, 71, 90, 101, 116, 131, 146, 161, 180)


def flatten_top(image: np.ndarray, distance: float, elevation: float, hfov: float) -> np.ndarray:
    """스캔 카메라 영상(BGR)에서 박스 윗면을 바로 위에서 본 정사각형 영상으로 편다. 길이 mm, 각도 deg."""
    h, w = image.shape[:2]
    focal = w / 2 / math.tan(math.radians(hfov / 2))
    c, s = math.cos(math.radians(elevation)), math.sin(math.radians(elevation))
    eye = np.array([distance * c, 0, distance * s])  # 원점은 박스 윗면 중심
    forward, right = np.array([-c, 0, -s]), np.array([0, 1, 0])
    up = np.cross(right, forward)
    corners = [(-HALF_MM, -HALF_MM), (HALF_MM, -HALF_MM), (HALF_MM, HALF_MM), (-HALF_MM, HALF_MM)]
    src = []
    for x, y in corners:
        ray = np.array([x, y, 0]) - eye
        depth = ray @ forward
        src.append((w / 2 + focal * (ray @ right) / depth, h / 2 - focal * (ray @ up) / depth))
    dst = [((y + HALF_MM) * PX_PER_MM, (x + HALF_MM) * PX_PER_MM) for x, y in corners]
    side = 2 * HALF_MM * PX_PER_MM
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(np.float32(src), np.float32(dst)), (side, side), flags=cv2.INTER_CUBIC)


def main() -> None:
    cfg = yaml.safe_load((ws.HERE / "workcell.yaml").read_text(encoding="utf-8"))
    scan = cfg["cameras"]["scan"]
    want = ean13(cfg["slot_box"]["product"])[0]
    detector = cv2.barcode.BarcodeDetector()
    count = [0, 0]
    for off in OFF_ANGLES:
        cfg["slot_box"]["yaw"] = 90 - off
        _, cams, _ = ws.build_workcell(cfg)
        ws.app_utils.play()
        ws.step(40)
        ws.capture({"scan": cams["scan"]})
        image = cv2.imread(str(ws.OUT / "scan.png"))
        flat = flatten_top(image, scan["distance"], scan["elevation"], scan["hfov"])
        read = [detector.detectAndDecode(im)[0] == want for im in (image, flat)]
        count = [n + r for n, r in zip(count, read)]
        print(f"[스캔] {off:3d}도 틀어짐: 원본 {'읽음' if read[0] else '실패'}, 편 뒤 {'읽음' if read[1] else '실패'}", flush=True)
        ws.app_utils.stop()
        ws.step(1)
    print(f"[스캔] 합계: 원본 {count[0]}/{len(OFF_ANGLES)}, 편 뒤 {count[1]}/{len(OFF_ANGLES)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        ws.simulation_app.close()
