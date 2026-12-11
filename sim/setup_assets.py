"""SO-101 MuJoCo 모델을 고정된 커밋에서 내려받는다.

메시 파일이 약 19MB라 이 레포에 넣지 않고 `sim/third_party/`(gitignore)에 받는다.
사용법: 레포 루트에서 `python sim/setup_assets.py`
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/TheRobotStudio/SO-ARM100.git"
COMMIT = "141aea7bcac2744d92998e30268c413202a56f96"
SPARSE_PATH = "Simulation/SO101"

SIM_DIR = Path(__file__).resolve().parent
DEST = SIM_DIR / "third_party" / "so_arm100"
MODEL_XML = DEST / "Simulation" / "SO101" / "so101_new_calib.xml"


def run(args: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def current_commit() -> str | None:
    if not (DEST / ".git").exists():
        return None
    try:
        return run(["git", "rev-parse", "HEAD"], cwd=DEST)
    except subprocess.CalledProcessError:
        return None


def main() -> int:
    if MODEL_XML.exists() and current_commit() == COMMIT:
        print(f"이미 받아 둔 모델을 쓴다: {MODEL_XML.relative_to(SIM_DIR.parent)}")
        return 0

    DEST.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not (DEST / ".git").exists():
            run(["git", "clone", "--filter=blob:none", "--no-checkout", REPO_URL, str(DEST)])
        run(["git", "sparse-checkout", "set", SPARSE_PATH], cwd=DEST)
        run(["git", "checkout", COMMIT], cwd=DEST)
    except subprocess.CalledProcessError as error:
        print("모델을 내려받지 못했다.", file=sys.stderr)
        print(error.stderr, file=sys.stderr)
        return 1

    if not MODEL_XML.exists():
        print(f"내려받았지만 모델 파일이 없다: {MODEL_XML}", file=sys.stderr)
        return 1
    print(f"SO-101 모델을 받았다 (커밋 {COMMIT[:7]}): {MODEL_XML.relative_to(SIM_DIR.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
