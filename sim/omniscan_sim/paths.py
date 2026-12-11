"""레포 안의 경로. 컴퓨터마다 다른 절대 경로를 코드에 박지 않는다."""

from __future__ import annotations

from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = SIM_DIR.parent
CONFIG_DIR = SIM_DIR / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "default.yaml"
OUT_DIR = SIM_DIR / "out"
SO101_DIR = SIM_DIR / "third_party" / "so_arm100" / "Simulation" / "SO101"
SO101_XML = SO101_DIR / "so101_new_calib.xml"


def require_so101() -> Path:
    """SO-101 모델 경로를 돌려준다. 없으면 받는 방법을 알려 준다."""
    if not SO101_XML.exists():
        raise FileNotFoundError(
            "SO-101 모델이 없다. 레포 루트에서 `python sim/setup_assets.py`를 먼저 실행한다."
        )
    return SO101_XML


def out_dir(*parts: str) -> Path:
    path = OUT_DIR.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path
