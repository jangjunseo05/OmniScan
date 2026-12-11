"""M5: 지표 집계."""

import csv

import pytest

from omniscan_sim import metrics
from omniscan_sim.task import FELL, ISOLATED_MANUAL, ISOLATED_TRAY, SCANNED, ItemRecord, PileResult


def pile(mode, outcomes, pushes=0, duration=30.0, **item_fields):
    items = []
    for box_id, outcome in enumerate(outcomes):
        record = ItemRecord(box_id=box_id, outcome=outcome, initial_barcode="top", passive_ok=box_id == 0, pick_attempts=1)
        if outcome == SCANNED:
            record.picked = record.placements = 1
        for key, value in item_fields.items():
            setattr(record, key, value)
        items.append(record)
    return PileResult(mode=mode, items=items, pushes=pushes, duration=duration, stop_reason="done")


@pytest.fixture()
def records():
    runs = [
        ("medium", 0, "none", pile("none", [""] * 4)),
        ("medium", 0, "direct", pile("direct", [SCANNED, SCANNED, ISOLATED_MANUAL, FELL], duration=40.0)),
        ("medium", 0, "push", pile("push", [SCANNED, SCANNED, SCANNED, ISOLATED_TRAY], pushes=3, duration=48.0)),
        ("medium", 1, "none", pile("none", [""] * 4)),
        ("medium", 1, "direct", pile("direct", [SCANNED, SCANNED, SCANNED, SCANNED], duration=24.0)),
        ("medium", 1, "push", pile("push", [SCANNED, SCANNED, SCANNED, SCANNED], pushes=1, duration=32.0)),
    ]
    items = [row for d, s, c, p in runs for row in metrics.item_rows(d, s, c, p)]
    piles = [metrics.pile_row(d, s, c, p) for d, s, c, p in runs]
    return items, piles


def test_summary_rates(records):
    items, piles = records
    summary = {e["condition"]: e for e in metrics.summarize(items, piles)}
    none, direct, push = summary["none"], summary["direct"], summary["push"]
    assert none["boxes"] == 8 and none["success_rate"] == pytest.approx(2 / 8)  # 더미마다 박스 0만 통과
    assert none["barcode_visible_rate"] == 1.0
    assert direct["success_rate"] == pytest.approx(6 / 8)
    assert direct["isolation_rate"] == pytest.approx(1 / 8) and direct["fell_rate"] == pytest.approx(1 / 8)
    assert push["success_rate"] == pytest.approx(7 / 8) and push["isolated_tray"] == 1
    assert push["mean_pushes_per_pile"] == pytest.approx(2.0) and push["piles_pushed"] == 2
    assert push["time_per_box"] == pytest.approx(80.0 / 8) and push["time_per_scanned"] == pytest.approx(80.0 / 7)
    assert direct["piles_all_scanned"] == 1
    assert direct["pick_success_rate"] == pytest.approx(6 / 8) and direct["placement_success_rate"] == 1.0


def test_improvement_is_push_minus_direct(records):
    items, piles = records
    gains = metrics.improvements(metrics.summarize(items, piles))
    assert len(gains) == 1 and gains[0]["density"] == "medium"
    assert gains[0]["gain"] == pytest.approx(7 / 8 - 6 / 8)
    assert "+12.5%p" in metrics.format_improvements(gains)


def test_none_condition_rows_use_passive_judgement(records):
    items, _ = records
    none_rows = [r for r in items if r["condition"] == "none"]
    assert {r["outcome"] for r in none_rows} == {metrics.PASSED, metrics.NOT_PASSED}
    assert sum(r["outcome"] == metrics.PASSED for r in none_rows) == 2


def test_failure_reasons_and_rates_with_double_pick():
    run = pile("direct", [SCANNED, ISOLATED_MANUAL], pick_attempts=2, double_picks=1, reason="")
    run.items[1].reason = "grasp_failed"
    items = metrics.item_rows("high", 3, "direct", run)
    piles = [metrics.pile_row("high", 3, "direct", run)]
    entry = metrics.summarize(items, piles)[0]
    assert entry["double_pick_rate"] == pytest.approx(2 / 4)
    failures = metrics.failure_reasons(items)
    assert failures == [{"density": "high", "condition": "direct", "outcome": ISOLATED_MANUAL, "reason": "grasp_failed", "count": 1}]
    table = metrics.format_summary([entry])
    assert "높음" in table and "(나) 바로 집기" in table


def test_empty_group_does_not_divide_by_zero():
    run = pile("push", [ISOLATED_MANUAL], pick_attempts=0)
    entry = metrics.summarize(metrics.item_rows("low", 0, "push", run), [metrics.pile_row("low", 0, "push", run)])[0]
    assert entry["pick_success_rate"] is None and entry["placement_success_rate"] is None and entry["time_per_scanned"] is None
    assert "-" in metrics.format_summary([entry])


def test_logs_round_trip(tmp_path, records):
    items, piles = records
    metrics.write_jsonl(tmp_path / "items.jsonl", items)
    metrics.write_csv(tmp_path / "items.csv", items)
    metrics.write_csv(tmp_path / "piles.csv", piles)
    assert metrics.read_jsonl(tmp_path / "items.jsonl") == items
    with open(tmp_path / "piles.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(piles) and rows[2]["pushes"] == "3" and rows[2]["condition"] == "push"
