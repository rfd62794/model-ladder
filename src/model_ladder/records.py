"""Attempt records: one scrubbed JSON line per rung attempt, plus the two
readers that make them useful (summary and fine-tuning export).

Row format (one JSON object per line):

    id, run, step, ts, job, rung, tier, model, prompt, answer,
    ok, reason, grade, latency, error, truncated

`run` groups the attempts of one ladder run; `step` is the 0-based position
on the ladder (0 = the cheapest rung that ran). Text fields (prompt, answer,
reason) are scrubbed and then cut to `max_chars`. `truncated` says whether
the prompt or answer was cut; export skips those rows.
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from model_ladder.ladder import TIERS
from model_ladder.scrub import scrub, scrub_and_clip

DEFAULT_MAX_CHARS = 20_000

if sys.platform == "win32":
    import msvcrt

# Windows byte-range locks are mandatory, so writers lock one byte far past any
# real end of file: readers of the records are never blocked.
_LOCK_OFFSET = 1 << 40
_LOCK_TIMEOUT = 30.0


@contextmanager
def _append_lock(fd: int) -> Iterator[None]:
    """Serialize appends between processes on Windows, where O_APPEND seeks and
    writes in two steps and concurrent writers overwrite each other. Does
    nothing on POSIX, or for anything that is not a regular file."""
    if sys.platform != "win32" or not stat.S_ISREG(os.fstat(fd).st_mode):
        yield
        return
    deadline = time.monotonic() + _LOCK_TIMEOUT
    while True:
        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        try:
            # LK_LOCK would retry only once a second; poll instead.
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.001)
    try:
        yield
    finally:
        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def _owner_only(fd: int) -> None:
    """Make the open file owner-only (drop group and other bits).

    The mode given to `os.open` only applies when the file is created, so a
    records file that already existed with looser permissions (say 0644 from
    an editor or a `touch`) would keep them while prompts are appended. Only
    regular files we own are touched: never a device such as /dev/null, and
    never someone else's file. POSIX only; elsewhere this does nothing."""
    if not (hasattr(os, "fchmod") and hasattr(os, "geteuid")):
        return
    info = os.fstat(fd)
    if (stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
            and info.st_mode & 0o077):
        os.fchmod(fd, stat.S_IMODE(info.st_mode) & 0o700)


def append_line(path: str | os.PathLike[str], row: dict[str, Any]) -> None:
    """Append `row` as one JSON line with a single O_APPEND write, so several
    processes on one machine can record into one file without interleaving
    lines (a local filesystem; NFS does not promise atomic appends). Windows
    does not either, so writers there take a file lock first. On POSIX the file
    is kept owner-only (0600 when new, group and other bits dropped when it
    already existed): it holds prompts and answers."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(row, ensure_ascii=False, sort_keys=False) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
    fd = os.open(target, flags, 0o600)
    try:
        _owner_only(fd)
        with _append_lock(fd):
            written = os.write(fd, data)
        if written != len(data):
            # Regular files do not short-write in practice; if one ever does,
            # fail loudly rather than finish the line in a second write that
            # another process could interleave with.
            raise OSError(f"short write to {target}: {written} of {len(data)} bytes")
    finally:
        os.close(fd)


class Recorder:
    """Writes each attempt `run()` hands it to a JSONL file.

    `enabled=False` turns recording off without changing the call site.
    `extra_patterns` adds your own scrub patterns."""

    def __init__(self, path: str | os.PathLike[str], *, enabled: bool = True,
                 max_chars: int = DEFAULT_MAX_CHARS,
                 extra_patterns: Iterable[str | re.Pattern[str]] = ()):
        if max_chars < 1:
            raise ValueError("max_chars must be at least 1")
        self.path = Path(path)
        self.enabled = enabled
        self.max_chars = max_chars
        self.extra_patterns = tuple(extra_patterns)

    def clean(self, row: dict[str, Any]) -> dict[str, Any]:
        """The row as it may be stored: text scrubbed, then clipped."""
        out = dict(row)
        truncated = False
        for key in ("prompt", "answer", "reason"):
            if out.get(key) is None:
                continue
            out[key], cut = scrub_and_clip(out[key], self.max_chars, self.extra_patterns)
            truncated = truncated or (cut and key != "reason")
        out["truncated"] = truncated
        return {"id": uuid.uuid4().hex,
                "ts": datetime.now(UTC).isoformat(timespec="milliseconds"), **out}

    def record(self, row: dict[str, Any]) -> None:
        if self.enabled:
            append_line(self.path, self.clean(row))


def load(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Every well-formed row in the file; broken lines (bad JSON, bad UTF-8,
    not an object) are skipped."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _trainable(row: dict[str, Any]) -> bool:
    return bool(row.get("ok")) and not row.get("truncated") and bool(row.get("answer"))


def summary(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per (job, rung, model): attempts, pass rate, fallback rate (share of
    attempts made after a cheaper rung failed), grade distribution, mean
    latency and the training pool (passing, untruncated attempts).
    Sorted by job, then cheapest tier first."""
    groups: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {"attempts": 0, "passed": 0, "fallback": 0, "pool": 0,
                 "latency": 0.0, "grades": Counter(), "tier": ""})
    for row in rows:
        key = (str(row.get("job")), str(row.get("rung")), str(row.get("model")))
        g = groups[key]
        g["tier"] = str(row.get("tier") or "")
        g["attempts"] += 1
        g["passed"] += bool(row.get("ok"))
        g["fallback"] += (row.get("step") or 0) > 0
        g["pool"] += _trainable(row)
        g["latency"] += float(row.get("latency") or 0.0)
        g["grades"][str(row.get("grade"))] += 1
    out = []
    for (job, rung, model), g in groups.items():
        n = g["attempts"]
        out.append({
            "job": job, "rung": rung, "tier": g["tier"], "model": model, "attempts": n,
            "passed": g["passed"], "pass_rate": round(g["passed"] / n, 3),
            "fallback_rate": round(g["fallback"] / n, 3),
            "grades": dict(sorted(g["grades"].items())),
            "mean_latency": round(g["latency"] / n, 3), "training_pool": g["pool"],
        })
    rank = {tier: i for i, tier in enumerate(TIERS)}
    out.sort(key=lambda r: (r["job"], rank.get(r["tier"], 99), r["rung"]))
    return out


def job_summary(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per job: how many runs, how many ended with a passing answer, and how
    many were served by the first rung tried. A job whose runs are nearly all
    served at step 0 is one that can stay on the cheap model."""
    runs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        run = runs[str(row.get("job"))].setdefault(str(row.get("run")), {"served": None})
        if row.get("ok"):
            run["served"] = (row.get("step") or 0, str(row.get("rung")))
    out = []
    for job, by_run in sorted(runs.items()):
        served = [r["served"] for r in by_run.values() if r["served"] is not None]
        first = sum(1 for step, _ in served if step == 0)
        out.append({
            "job": job, "runs": len(by_run), "solved": len(served),
            "first_rung_share": round(first / len(by_run), 3) if by_run else 0.0,
            "served_by": dict(Counter(rung for _, rung in served).most_common()),
        })
    return out


def export(rows: Iterable[dict[str, Any]], out_path: str | os.PathLike[str], *,
           job: str | None = None, min_grade: float | None = None,
           system: str | None = None,
           extra_patterns: Iterable[str | re.Pattern[str]] = ()) -> int:
    """Write passing attempts as chat-style fine-tuning JSONL:
    {"messages": [{"role": "system", ...}?, {"role": "user", ...},
    {"role": "assistant", ...}]}. The system message is only added when
    `system` is given. Filters: `job`, and `min_grade` (rows without a grade
    are left out when it is set). Truncated rows and exact duplicates are
    skipped. Returns the number of examples written.

    Prompt and answer are scrubbed again here (plus `extra_patterns`), so
    rows that did not come through a Recorder, or were written before a
    pattern was added, cannot carry raw secrets into a file meant to leave
    the machine. The output file is kept owner-only like the records."""
    seen: set[tuple[str, str]] = set()
    lines = []
    for row in rows:
        if not _trainable(row) or (job is not None and row.get("job") != job):
            continue
        grade = row.get("grade")
        if min_grade is not None and (not isinstance(grade, int | float) or grade < min_grade):
            continue
        pair = (scrub(str(row.get("prompt") or ""), extra_patterns),
                scrub(str(row["answer"]), extra_patterns))
        if not pair[0] or pair in seen:
            continue
        seen.add(pair)
        messages = [{"role": "system", "content": system}] if system else []
        messages += [{"role": "user", "content": pair[0]},
                     {"role": "assistant", "content": pair[1]}]
        lines.append(json.dumps({"messages": messages}, ensure_ascii=False))
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        _owner_only(fd)
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write("".join(line + "\n" for line in lines))
    return len(lines)
