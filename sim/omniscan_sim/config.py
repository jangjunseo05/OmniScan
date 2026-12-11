"""설정 파일 읽기. 숫자는 코드에 박지 않고 `configs/default.yaml`에 둔다."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .paths import DEFAULT_CONFIG


class Config(dict):
    """`cfg.surface.friction`처럼 점으로 읽을 수 있는 dict."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as error:
            raise AttributeError(key) from error
        return Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Config({k: _wrap(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def _merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    """설정을 읽는다. `overrides`는 같은 구조의 dict로 일부 값만 바꾼다."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if overrides:
        _merge(raw, copy.deepcopy(overrides))
    return _wrap(raw)


def set_by_path(overrides: dict, dotted: str, value: Any) -> dict:
    """`"surface.friction"` 같은 경로로 덮어쓸 값을 넣는다."""
    node = overrides
    keys = dotted.split(".")
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value
    return overrides
