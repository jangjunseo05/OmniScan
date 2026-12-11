"""테스트에서 `omniscan_sim` 패키지를 찾을 수 있게 경로를 잡는다."""

import sys
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent.parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))
