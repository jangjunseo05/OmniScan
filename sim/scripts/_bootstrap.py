"""스크립트를 `python sim/scripts/<이름>.py`로 바로 실행할 수 있게 패키지 경로를 잡는다."""

import sys
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent.parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

# Windows 콘솔에서 한글 출력이 깨지지 않게 한다.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")
