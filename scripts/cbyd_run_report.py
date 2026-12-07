#!/usr/bin/env python3
"""Score stored eval runs on the CbyD product-blind benchmark (cbyd_quality_v1).

  python scripts/cbyd_run_report.py --eval-run-id <id> [--eval-run-id <id> ...] \
      --suite cbyd_v1 --split dev [--out report.json]

Reads case results from the Wiggum store, scores each case's predicted product
set against the frozen split's evaluator-only truth, and aggregates with a
cluster bootstrap over the split's ``component``. Prints a compact summary
(top-1 strict/relaxed with 95% cluster CIs, stereo given constitution,
abstentions, cost, wall time, failure taxonomy). The sealed ``test_holdout``
split is refused. Reports go under the data root, never in this repo. Report CbyD
numbers as an external-literature benchmark, with model and date.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechanistic_agent.cbyd.run_report import load_truth, report_for_eval_run  # noqa: E402
from mechanistic_agent.data_paths import data_root, db_path  # noqa: E402

OPEN_SPLITS = ("explore", "dev", "calibration")


def _fmt(metric: dict) -> str:
    if not metric or metric.get("mean") is None:
        return "n/a"
    lo, hi = metric["ci"]
    return f"{metric['mean']:.3f} [{lo:.3f}, {hi:.3f}] (n={metric['n_cases']}, clusters={metric['n_clusters']})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-run-id", action="append", required=True)
    parser.add_argument("--suite", default="cbyd_v1")
    parser.add_argument("--split", default="dev", choices=OPEN_SPLITS)
    parser.add_argument("--split-file", help="Override the split jsonl path (tests)")
    parser.add_argument("--db", help="SQLite store (default: the data root's mechanistic.db)")
    parser.add_argument("--out", help="Write the full JSON report here (default: <data_root>/evals/cbyd/<suite>/reports/)")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from mechanistic_agent.core.db import RunStore

    split_file = Path(args.split_file) if args.split_file else data_root() / "evals" / "cbyd" / args.suite / f"{args.split}.jsonl"
    if "sealed" in split_file.parts or "test_holdout" in split_file.name:
        parser.error("the sealed test_holdout split is never scored by this tool")
    truth = load_truth(split_file)
    store = RunStore(Path(args.db) if args.db else db_path())

    reports = {}
    for eval_run_id in args.eval_run_id:
        report = report_for_eval_run(store, eval_run_id, truth, n_bootstrap=args.bootstrap, seed=args.seed)
        report["suite"], report["split"] = args.suite, args.split
        reports[eval_run_id] = report
        s = report["summary"]
        run = report["eval_run"]
        print(f"== {eval_run_id} {run.get('run_group_name')} model={run.get('model')} thinking={run.get('thinking_level')}")
        print(f"  top1_strict   {_fmt(s['metrics']['top1_strict'])}")
        print(f"  top1_relaxed  {_fmt(s['metrics']['top1_relaxed'])}")
        print(f"  stereo|constitution {_fmt(s['stereo_correct_given_relaxed'])}")
        print(f"  path_invalid  {_fmt(report['path_invalid_rate'])}")
        print(f"  abstained {s['n_abstained']}/{s['n_cases']}  cost {report['cost']}  wall {report['wall_time']}")
        print(f"  failures {report['failures']}")
        if report["cases_without_truth"]:
            print(f"  WARNING {len(report['cases_without_truth'])} case(s) not in split {args.split}")

    out = Path(args.out) if args.out else (
        data_root() / "evals" / "cbyd" / args.suite / "reports" / f"{'_'.join(args.eval_run_id)}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reports if len(reports) > 1 else next(iter(reports.values())), indent=2, default=str))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
