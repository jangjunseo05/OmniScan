"""M5: 밀집도 3수준 × 시드 × 조건 3가지를 돌리고 집계표를 낸다.

조건: (가) 개입 없음, (나) 밀지 않고 바로 집기, (다) 밀어서 드러낸 뒤 집기.
사용법: 레포 루트에서
  python sim/scripts/run_eval.py                                  # 밀집도 3 × 시드 20 × 조건 3
  python sim/scripts/run_eval.py --seeds 5 --densities medium     # 일부만
  python sim/scripts/run_eval.py --set surface.friction=0.5 --tag friction_0.5   # 마찰 민감도
결과는 sim/out/eval/<tag>/ 에 쌓인다: items.jsonl·items.csv(건 단위), piles.csv(더미 단위),
events.jsonl(밀기·집기 기록), summary.md·summary.json(집계).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import _bootstrap  # noqa: F401

from omniscan_sim import metrics
from omniscan_sim.config import load_config
from omniscan_sim.paths import REPO_DIR, out_dir
from omniscan_sim.scene import DENSITY_LEVELS

from run_episode import parse_overrides, run_pile


def _job(job: tuple) -> dict:
    density, seed, condition, overrides, policy = job
    cfg = load_config(overrides=overrides)
    started = time.perf_counter()
    pile = run_pile(cfg, density, seed, condition, policy)
    return {
        "items": metrics.item_rows(density, seed, condition, pile),
        "pile": {**metrics.pile_row(density, seed, condition, pile), "wall_seconds": round(time.perf_counter() - started, 2)},
        "events": [{"density": density, "seed": seed, "condition": condition, **event} for event in pile.events],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--densities", nargs="+", default=list(DENSITY_LEVELS), choices=DENSITY_LEVELS)
    parser.add_argument("--seeds", type=int, default=20, help="시드 개수 (0부터)")
    parser.add_argument("--conditions", nargs="+", default=list(metrics.CONDITIONS), choices=metrics.CONDITIONS)
    parser.add_argument("--policy", default="rule", choices=["rule", "random"], help="(다)에서 쓰는 밀기 정책")
    parser.add_argument("--set", nargs="*", default=[], metavar="경로=값", help="설정 값 덮어쓰기. 예: surface.friction=0.5")
    parser.add_argument("--tag", default="default", help="결과 폴더 이름")
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)), help="동시에 돌릴 프로세스 수")
    args = parser.parse_args()

    overrides = parse_overrides(args.set)
    jobs = [(d, s, c, overrides, args.policy) for d in args.densities for c in args.conditions for s in range(args.seeds)]
    started = time.perf_counter()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_job, jobs))  # 순서를 지켜 받으므로 결과 파일이 실행마다 같다
    else:
        results = [_job(job) for job in jobs]
    elapsed = time.perf_counter() - started

    items = [row for r in results for row in r["items"]]
    piles = [r["pile"] for r in results]
    events = [event for r in results for event in r["events"]]
    folder = out_dir("eval", args.tag)
    metrics.write_jsonl(folder / "items.jsonl", items)
    metrics.write_csv(folder / "items.csv", items)
    metrics.write_csv(folder / "piles.csv", piles)
    metrics.write_jsonl(folder / "events.jsonl", events)

    summary = metrics.summarize(items, piles)
    gains = metrics.improvements(summary)
    failures = metrics.failure_reasons(items)
    settings = ", ".join(args.set) if args.set else "기본 설정"
    text = "\n\n".join(
        [
            f"# 평가 집계 ({args.tag})",
            f"설정: {settings}. 밀집도 {len(args.densities)}수준 × 시드 {args.seeds}개 × 조건 {len(args.conditions)}가지, 밀기 정책 `{args.policy}`.\n"
            "모든 값은 시뮬레이션 값이다. 실제 장비의 성능이 아니다.",
            "## 밀집도·조건별 집계",
            metrics.format_summary(summary),
            "## (가) 개입 없음의 내역",
            metrics.format_baseline(summary) if any(e["condition"] == metrics.CONDITION_NONE for e in summary) else "(가)를 돌리지 않았다.",
            "## 밀기 전·후 성공률 향상폭",
            metrics.format_improvements(gains) if gains else "(나)와 (다)를 모두 돌려야 계산한다.",
            "## 스캔까지 가지 못한 박스의 사유",
            metrics.format_failures(failures) if failures else "없음",
        ]
    )
    (folder / "summary.md").write_text(text + "\n", encoding="utf-8")
    (folder / "summary.json").write_text(
        json.dumps({"settings": args.set, "seeds": args.seeds, "policy": args.policy, "summary": summary, "improvements": gains, "failures": failures}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(text)
    print(f"\n더미 {len(piles)}개 처리, 실행 시간 {elapsed:.0f}초 (프로세스 {args.workers}개)")
    print(f"결과 폴더: {folder.relative_to(REPO_DIR).as_posix()}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
