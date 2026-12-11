"""지표 기록과 집계. 건 단위 로그(JSON Lines, CSV)와 밀집도·조건별 집계표를 만든다.

`interfaces.py`와 `task.py`의 기록 형식만 쓴다. 시뮬레이터를 모른다.
여기서 나오는 값은 넣어 준 기록을 센 것이다. 시뮬레이션 기록이면 시뮬레이션 값이다.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from .task import FELL, ISOLATED_MANUAL, ISOLATED_TRAY, SCANNED, PileResult

CONDITION_NONE = "none"  # (가) 개입 없음
CONDITION_DIRECT = "direct"  # (나) 밀지 않고 바로 집기
CONDITION_PUSH = "push"  # (다) 밀어서 드러낸 뒤 집기
CONDITIONS = (CONDITION_NONE, CONDITION_DIRECT, CONDITION_PUSH)
CONDITION_LABELS = {
    CONDITION_NONE: "(가) 개입 없음",
    CONDITION_DIRECT: "(나) 바로 집기",
    CONDITION_PUSH: "(다) 밀고 집기",
}
DENSITY_LABELS = {"low": "낮음", "medium": "중간", "high": "높음"}

PASSED = "passed"  # (가)에서 손대지 않아도 읽을 수 있는 상태
NOT_PASSED = "not_passed"


def item_rows(density: str, seed: int, condition: str, pile: PileResult) -> list[dict]:
    """박스 하나가 한 줄인 건 단위 기록."""
    rows = []
    for item in pile.items:
        row = {"density": density, "seed": seed, "condition": condition, **asdict(item)}
        if condition == CONDITION_NONE:
            row["outcome"] = PASSED if item.passive_ok else NOT_PASSED
            row["reason"] = item.passive_reason
        rows.append(row)
    return rows


def pile_row(density: str, seed: int, condition: str, pile: PileResult) -> dict:
    """더미 하나가 한 줄인 기록."""
    return {
        "density": density,
        "seed": seed,
        "condition": condition,
        "boxes": len(pile.items),
        "scanned": pile.count(SCANNED),
        "isolated_tray": pile.count(ISOLATED_TRAY),
        "isolated_manual": pile.count(ISOLATED_MANUAL),
        "fell": pile.count(FELL),
        "passive_ok": sum(item.passive_ok for item in pile.items),
        "pushes": pile.pushes,
        "push_rounds": pile.push_rounds,
        "duration": pile.duration,
        "stop_reason": pile.stop_reason,
    }


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else numerator / denominator


def summarize(items: list[dict], piles: list[dict]) -> list[dict]:
    """밀집도 × 조건별 집계.

    성공률            스캔 슬롯에 바르게 놓인 박스 수 ÷ 투입한 박스 수. (가)는 손대지 않아도 읽을 수 있는 박스의 비율
    집기 성공률        집어서 놓는 데까지 간 횟수 ÷ 집기 시도 횟수
    바르게 놓기 성공률  판정을 통과한 횟수 ÷ 스캔 슬롯에 놓은 횟수
    이중 처리 발생률    두 개가 함께 들린 횟수 ÷ 집기 시도 횟수
    격리 비율          격리 트레이로 가거나 사람이 치운 박스 수 ÷ 투입한 박스 수
    떨어짐 비율        작업면 밖으로 떨어진 박스 수 ÷ 투입한 박스 수
    평균 밀기 횟수      더미 하나를 끝까지 처리하는 동안의 밀기 횟수의 평균
    박스당 시간        더미 처리 시간 ÷ 투입한 박스 수
    """
    summary = []
    keys = sorted({(p["density"], p["condition"]) for p in piles}, key=lambda k: (_density_order(k[0]), CONDITIONS.index(k[1])))
    for density, condition in keys:
        rows = [r for r in items if r["density"] == density and r["condition"] == condition]
        group = [p for p in piles if p["density"] == density and p["condition"] == condition]
        boxes = len(rows)
        entry = {"density": density, "condition": condition, "piles": len(group), "boxes": boxes}
        if condition == CONDITION_NONE:
            passed = sum(r["outcome"] == PASSED for r in rows)
            barcode_up = sum(r["initial_barcode"] == "top" for r in rows)
            entry.update(
                success=passed,
                success_rate=_ratio(passed, boxes),
                barcode_visible_rate=_ratio(barcode_up, boxes),
                initial_graspable_rate=_ratio(sum(r["initial_graspable"] for r in rows), boxes),
            )
        else:
            scanned = sum(r["outcome"] == SCANNED for r in rows)
            attempts = sum(r["pick_attempts"] for r in rows)
            picked = sum(r["picked"] for r in rows)
            placements = sum(r["placements"] for r in rows)
            isolated = sum(r["outcome"] in (ISOLATED_TRAY, ISOLATED_MANUAL) for r in rows)
            fell = sum(r["outcome"] == FELL for r in rows)
            total_time = sum(p["duration"] for p in group)
            entry.update(
                success=scanned,
                success_rate=_ratio(scanned, boxes),
                pick_attempts=attempts,
                forced_attempts=sum(r["forced_attempts"] for r in rows),
                pick_success_rate=_ratio(picked, attempts),
                placements=placements,
                placement_success_rate=_ratio(placements - sum(r["placement_failures"] for r in rows), placements),
                double_picks=sum(r["double_picks"] for r in rows),
                double_pick_rate=_ratio(sum(r["double_picks"] for r in rows), attempts),
                isolated_tray=sum(r["outcome"] == ISOLATED_TRAY for r in rows),
                isolated_manual=sum(r["outcome"] == ISOLATED_MANUAL for r in rows),
                isolation_rate=_ratio(isolated, boxes),
                fell=fell,
                fell_rate=_ratio(fell, boxes),
                pushes=sum(p["pushes"] for p in group),
                mean_pushes_per_pile=_ratio(sum(p["pushes"] for p in group), len(group)),
                piles_pushed=sum(p["pushes"] > 0 for p in group),
                piles_all_scanned=sum(p["scanned"] == p["boxes"] for p in group),
                time_per_box=_ratio(total_time, boxes),
                time_per_scanned=_ratio(total_time, scanned),
            )
        summary.append(entry)
    return summary


def improvements(summary: list[dict]) -> list[dict]:
    """밀기 전·후 성공률 향상폭: (다)의 성공률 − (나)의 성공률, 밀집도별."""
    out = []
    for density in sorted({e["density"] for e in summary}, key=_density_order):
        by = {e["condition"]: e for e in summary if e["density"] == density}
        direct, push = by.get(CONDITION_DIRECT), by.get(CONDITION_PUSH)
        if direct is None or push is None or direct["success_rate"] is None or push["success_rate"] is None:
            continue
        none = by.get(CONDITION_NONE)
        out.append(
            {
                "density": density,
                "none": None if none is None else none["success_rate"],
                "direct": direct["success_rate"],
                "push": push["success_rate"],
                "gain": push["success_rate"] - direct["success_rate"],
                "mean_pushes_per_pile": push["mean_pushes_per_pile"],
            }
        )
    return out


def failure_reasons(items: list[dict]) -> list[dict]:
    """스캔까지 가지 못한 박스의 사유별 건수(밀집도 × 조건)."""
    counts: dict[tuple, int] = {}
    for row in items:
        if row["outcome"] in (SCANNED, PASSED):
            continue
        key = (row["density"], row["condition"], row["outcome"], row["reason"])
        counts[key] = counts.get(key, 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: (_density_order(kv[0][0]), CONDITIONS.index(kv[0][1]), -kv[1]))
    return [{"density": k[0], "condition": k[1], "outcome": k[2], "reason": k[3], "count": v} for k, v in ordered]


def _density_order(density: str) -> int:
    order = ("low", "medium", "high")
    return order.index(density) if density in order else len(order)


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def _num(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def format_summary(summary: list[dict], unit: str = "시뮬레이션 초") -> str:
    """집계표를 마크다운으로 만든다."""
    lines = [
        f"| 밀집도 | 조건 | 더미 | 박스 | 성공률 | 집기 성공률 | 바르게 놓기 성공률 | 이중 처리 발생률 | 격리 비율 | 떨어짐 비율 | 평균 밀기 횟수 | 박스당 시간({unit}) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in summary:
        head = f"| {DENSITY_LABELS.get(e['density'], e['density'])} | {CONDITION_LABELS[e['condition']]} | {e['piles']} | {e['boxes']} | {_pct(e['success_rate'])} ({e['success']}/{e['boxes']}) "
        if e["condition"] == CONDITION_NONE:
            lines.append(head + "| - | - | - | - | - | - | - |")
        else:
            lines.append(
                head
                + f"| {_pct(e['pick_success_rate'])} ({e['pick_attempts']}회) | {_pct(e['placement_success_rate'])} ({e['placements']}회) "
                + f"| {_pct(e['double_pick_rate'])} ({e['double_picks']}회) | {_pct(e['isolation_rate'])} | {_pct(e['fell_rate'])} "
                + f"| {_num(e['mean_pushes_per_pile'])} | {_num(e['time_per_box'], 1)} |"
            )
    return "\n".join(lines)


def format_baseline(summary: list[dict]) -> str:
    """(가) 개입 없음의 내역: 바코드가 위로 보이는 비율과, 슬롯 기준(벨트 폭 방향 위치·회전)까지 만족하는 비율."""
    lines = [
        "| 밀집도 | 박스 | 바코드가 위를 향해 보임 | 그 가운데 슬롯 기준까지 만족 (= (가)의 성공률) | 처음부터 파지 가능 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for e in summary:
        if e["condition"] != CONDITION_NONE:
            continue
        lines.append(
            f"| {DENSITY_LABELS.get(e['density'], e['density'])} | {e['boxes']} | {_pct(e['barcode_visible_rate'])} "
            f"| {_pct(e['success_rate'])} | {_pct(e['initial_graspable_rate'])} |"
        )
    return "\n".join(lines)


def format_improvements(rows: list[dict]) -> str:
    lines = [
        "| 밀집도 | (가) 개입 없음 | (나) 바로 집기 | (다) 밀고 집기 | 향상폭 (다)−(나) | (다)의 더미당 평균 밀기 횟수 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {DENSITY_LABELS.get(r['density'], r['density'])} | {_pct(r['none'])} | {_pct(r['direct'])} | {_pct(r['push'])} "
            f"| {100 * r['gain']:+.1f}%p | {_num(r['mean_pushes_per_pile'])} |"
        )
    return "\n".join(lines)


def format_failures(rows: list[dict]) -> str:
    lines = ["| 밀집도 | 조건 | 결과 | 사유 | 건수 |", "| --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(
            f"| {DENSITY_LABELS.get(r['density'], r['density'])} | {CONDITION_LABELS[r['condition']]} | {r['outcome']} | {r['reason'] or '-'} | {r['count']} |"
        )
    return "\n".join(lines)
