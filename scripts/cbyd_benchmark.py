#!/usr/bin/env python3
"""CbyD product-blind benchmark: import, freeze splits, export blind eval sets.

  python scripts/cbyd_benchmark.py import --source ../wiggum-data/cbyd/repo
  python scripts/cbyd_benchmark.py splits --commit <sha> --suite cbyd_v1 --seed 20261207
  python scripts/cbyd_benchmark.py export-eval --commit <sha> --suite cbyd_v1 --split dev --tier A --max-cases 50

``export-eval`` writes an ``import_template`` payload for
``POST /api/eval_sets/import_template``; run it with ``python main.py eval
--eval-set-id <id> --hide-products`` (and ``main.py baseline ... --hide-products``
for the no-harness comparison). The sealed ``test_holdout`` split is refused
unless ``--official-run-reason`` and ``--actor`` are given, and opening it is
logged. Paths default to ``<data_root>/external/cbyd/<commit>`` and
``<data_root>/evals/cbyd/<suite>`` (``data_root`` = ``../wiggum-data``; see
docs/DATA_SETUP.md). No model calls, no network. Docs: docs/cbyd_benchmark.md.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechanistic_agent.cbyd import blind, ingest, splits  # noqa: E402
from mechanistic_agent.data_paths import data_root  # noqa: E402


def _external(commit: str, base: str | None) -> Path:
    return Path(base) if base else data_root() / "external" / "cbyd" / commit


def _suite_dir(suite: str, base: str | None) -> Path:
    return Path(base) if base else data_root() / "evals" / "cbyd" / suite


def cmd_import(args: argparse.Namespace) -> int:
    out_root = Path(args.out) if args.out else data_root() / "external" / "cbyd"
    manifest = ingest.import_release(
        Path(args.source),
        out_root,
        release=args.release,
        commit=args.commit,
        allow_dirty=args.allow_dirty,
        allow_count_change=args.allow_count_change,
        copy_raw=not args.no_raw_copy,
        review_confidence=args.review_confidence,
    )
    print(json.dumps({k: manifest[k] for k in ("source_commit", "n_route_files", "n_records", "tier_counts",
                                               "count_change")}, indent=2))
    print(f"wrote {out_root / manifest['source_commit']}")
    return 0


def cmd_splits(args: argparse.Namespace) -> int:
    src = _external(args.commit, args.cases_dir)
    manifest_in = json.loads((src / "manifest.json").read_text())
    cases = ingest.load_cases(src / "cases.jsonl")
    result = splits.build_splits(cases, seed=args.seed, max_sealed_component=args.max_sealed_component)
    out = _suite_dir(args.suite, args.out)
    manifest = splits.write_splits(
        cases, result, out, seed=args.seed, suite=args.suite,
        cases_sha256=manifest_in["cases_sha256"], source_commit=manifest_in["source_commit"],
        max_sealed_component=args.max_sealed_component,
    )
    excluded_path = out / "excluded_for_leakage.json"
    excluded_path.write_text(json.dumps(result.excluded, indent=1, sort_keys=True) + "\n")
    leak = manifest["leakage"]
    print(json.dumps({"splits": {k: v["n_cases"] for k, v in manifest["splits"].items()},
                      "excluded_for_leakage": leak["n_excluded_for_leakage"],
                      "leak_free": leak["leak_free"]}, indent=2))
    if not leak["leak_free"]:
        print("ERROR: a frozen split collides with another split", file=sys.stderr)
        return 1
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    suite = _suite_dir(args.suite, args.suite_dir)
    rows = splits.load_split(suite, args.split, official_run_reason=args.official_run_reason, actor=args.actor)
    tiers = set(args.tier)
    rows = [r for r in rows if r.get("tier") in tiers]
    if args.max_cases and len(rows) > args.max_cases:
        rows = sorted(random.Random(args.seed).sample(rows, args.max_cases), key=lambda r: r["case_id"])
    template, rejected = blind.build_eval_template(
        rows, name=f"cbyd_{args.suite}_{args.split}", version=args.suite)
    template["split"] = args.split
    template["suite_manifest_sha256"] = __import__("hashlib").sha256(
        (suite / "splits_manifest.json").read_bytes()).hexdigest()
    out = Path(args.out) if args.out else suite / "templates" / f"{args.split}_{'_'.join(sorted(tiers))}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(template, indent=1) + "\n")
    print(f"exported {len(template['cases'])} blind cases ({len(rejected)} refused for leaks) -> {out}")
    if rejected:
        (out.with_suffix(".rejected.json")).write_text(json.dumps(rejected, indent=1) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("import", help="import a pinned CbyD checkout")
    p.add_argument("--source", required=True, help="CbyD clone (or unpacked archive with --commit)")
    p.add_argument("--commit", help="pinned commit; required for a non-git directory")
    p.add_argument("--release", default="v2026.11")
    p.add_argument("--out", help="default <data_root>/external/cbyd")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--allow-count-change", metavar="REASON")
    p.add_argument("--no-raw-copy", action="store_true")
    p.add_argument("--review-confidence", type=float, default=ingest.DEFAULT_REVIEW_CONFIDENCE)
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("splits", help="freeze grouped splits for a suite version")
    p.add_argument("--commit", required=True)
    p.add_argument("--suite", required=True, help="e.g. cbyd_v1; a frozen suite is never overwritten")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-sealed-component", type=int, default=splits.DEFAULT_MAX_SEALED_COMPONENT)
    p.add_argument("--cases-dir", help="default <data_root>/external/cbyd/<commit>")
    p.add_argument("--out", help="default <data_root>/evals/cbyd/<suite>")
    p.set_defaults(func=cmd_splits)

    p = sub.add_parser("export-eval", help="write a product-blind import_template payload")
    p.add_argument("--suite", required=True)
    p.add_argument("--split", required=True, choices=splits.SPLITS)
    p.add_argument("--tier", nargs="+", default=["A"], choices=["A", "B"])
    p.add_argument("--max-cases", type=int, default=0)
    p.add_argument("--seed", type=int, default=0, help="sampling seed for --max-cases")
    p.add_argument("--suite-dir")
    p.add_argument("--out")
    p.add_argument("--official-run-reason", help="required for the sealed test_holdout split")
    p.add_argument("--actor", help="required for the sealed test_holdout split")
    p.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ingest.CbydImportError, splits.SplitAccessError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
