"""Command line: `model-ladder summary`, `model-ladder export`, `model-ladder demo`."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from model_ladder.contract import json_contract
from model_ladder.ladder import LadderFailed, Rung, run
from model_ladder.records import Recorder, export, job_summary, load, summary


def _table(rows: list[dict[str, Any]], columns: Sequence[str]) -> str:
    cells = [[str(r.get(c, "")) for c in columns] for r in rows]
    widths = [max([len(c)] + [len(row[i]) for row in cells]) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True))]
    lines.append("  ".join("-" * w for w in widths))
    lines += ["  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)) for row in cells]
    return "\n".join(lines)


def _print_summary(rows: list[dict[str, Any]], as_json: bool = False) -> None:
    by_rung, by_job = summary(rows), job_summary(rows)
    if as_json:
        print(json.dumps({"rungs": by_rung, "jobs": by_job}, indent=2))
        return
    if not rows:
        print("no records")
        return
    print(_table(by_job, ["job", "runs", "solved", "first_rung_share", "served_by"]))
    print()
    print(_table(by_rung, ["job", "rung", "tier", "model", "attempts", "pass_rate",
                           "fallback_rate", "training_pool", "mean_latency", "grades"]))


def _cmd_summary(args: argparse.Namespace) -> int:
    _print_summary(load(args.records), args.json)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    count = export(load(args.records), args.out, job=args.job, min_grade=args.min_grade,
                   system=args.system, extra_patterns=args.scrub_pattern)
    print(f"wrote {count} example(s) to {args.out}")
    return 0


# --- demo: a fake two-rung ladder, no network -------------------------------------

_LABELS = {"love": "positive", "great": "positive", "broken": "negative", "late": "negative"}


def _fake_small(prompt: str) -> str:
    """A cheap model that copes with short inputs and rambles on long ones."""
    text = prompt.split("Text:", 1)[-1].strip()
    if len(text) > 60:
        return "Well, it is hard to say. Probably positive overall!"
    label = next((v for k, v in _LABELS.items() if k in text.lower()), "neutral")
    return json.dumps({"label": label, "confidence": 0.6})


def _fake_medium(prompt: str) -> str:
    """A stronger model that always answers in the requested format."""
    text = prompt.split("Text:", 1)[-1].lower()
    label = next((v for k, v in _LABELS.items() if k in text), "neutral")
    return "```json\n" + json.dumps({"label": label, "confidence": 0.9}) + "\n```"


DEMO_TEXTS = (
    "I love this keyboard.",
    "The parcel arrived late again.",
    "It is a chair.",
    "The update was great at first, but after a week the sync was broken and support "
    "never replied, so I am not sure what to think any more.",
    "My login is alice and my password=hunter2-example, why does sync fail?",
)


def _cmd_demo(args: argparse.Namespace) -> int:
    path = Path(args.records) if args.records else \
        Path(tempfile.mkdtemp(prefix="model-ladder-demo-")) / "records.jsonl"
    rungs = [Rung("small", "free", "fake-small-1", _fake_small, timeout=5),
             Rung("medium", "cheap", "fake-medium-1", _fake_medium, timeout=5)]
    contract = json_contract({"label": str, "confidence": float},
                             enums={"label": {"positive", "negative", "neutral"}},
                             grade=lambda obj: obj["confidence"])
    recorder = Recorder(path)
    for text in DEMO_TEXTS:
        prompt = ('Classify the sentiment. Reply with JSON {"label": ..., "confidence": ...}.'
                  f"\nText: {text}")
        try:
            result = run(prompt, rungs, contract, job="sentiment", recorder=recorder)
        except LadderFailed as exc:
            print(f"FAILED  {text[:40]!r}: {exc}")
            continue
        assert result.rung is not None
        climbed = " (stepped up: " + "; ".join(result.failures) + ")" if result.failures else ""
        print(f"{result.rung.name:<7} {text[:40]!r}{climbed}")
    print(f"\nrecords: {path}\n")
    _print_summary(load(path))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="model-ladder", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("summary", help="pass rates, fallback rates and training pool per rung")
    p.add_argument("records", help="attempt records (JSONL)")
    p.add_argument("--json", action="store_true", help="print JSON instead of tables")
    p.set_defaults(func=_cmd_summary)

    p = sub.add_parser("export", help="passing attempts as chat fine-tuning JSONL")
    p.add_argument("records", help="attempt records (JSONL)")
    p.add_argument("--out", required=True, help="output JSONL file")
    p.add_argument("--job", help="only this job")
    p.add_argument("--min-grade", type=float, help="only attempts graded at least this")
    p.add_argument("--system", help="system message to put on every example")
    p.add_argument("--scrub-pattern", action="append", default=[], metavar="REGEX",
                   help="extra pattern to mask on export (repeatable)")
    p.set_defaults(func=_cmd_export)

    p = sub.add_parser("demo", help="run a fake two-rung ladder (no network)")
    p.add_argument("--records", help="where to write records (default: a temp dir)")
    p.set_defaults(func=_cmd_demo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"model-ladder: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        # Output piped into `head` or similar that closed early: not an error.
        # Point stdout at devnull so the flush at exit does not raise again.
        with contextlib.suppress(OSError, ValueError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
