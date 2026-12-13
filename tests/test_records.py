"""Attempt records: scrubbed rows, owner-only files, concurrent appends,
summary and fine-tuning export."""

import json
import os
import secrets
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from model_ladder import Recorder, Rung, json_contract, run
from model_ladder.records import append_line, export, job_summary, load, summary

GOOD = json.dumps({"label": "ham"})
CONTRACT = json_contract({"label": str}, grade=lambda obj: 1.0)


def fake_token():
    return "ghp_" + secrets.token_hex(18)


def two_rungs(first_answer="junk"):
    return [Rung("small", "free", "m-small", lambda p: first_answer),
            Rung("medium", "cheap", "m-medium", lambda p: GOOD)]


def test_rows_are_scrubbed_clipped_and_carry_every_field(tmp_path):
    path = tmp_path / "r.jsonl"
    token = fake_token()
    run("token " + token + " " + "x" * 500, two_rungs("leak " + token), CONTRACT,
        job="classify", recorder=Recorder(path, max_chars=200))
    raw = path.read_text(encoding="utf-8")
    assert token not in raw
    rows = load(path)
    assert len(rows) == 2
    expected = {"id", "ts", "run", "step", "job", "rung", "tier", "model", "prompt", "answer",
                "ok", "reason", "grade", "latency", "error", "truncated"}
    assert all(set(r) == expected for r in rows)
    assert all(len(r["prompt"]) <= 200 and r["truncated"] for r in rows)
    first, second = rows
    assert (first["rung"], first["ok"], first["step"], first["tier"]) == ("small", False, 0, "free")
    assert (second["rung"], second["ok"], second["grade"]) == ("medium", True, 1.0)
    assert first["run"] == second["run"] and first["id"] != second["id"]


def test_error_messages_are_scrubbed_too(tmp_path):
    token = fake_token()

    def boom(prompt):
        raise RuntimeError("auth failed for " + token)
    path = tmp_path / "r.jsonl"
    run("t", [Rung("a", "free", "m-a", boom), Rung("b", "cheap", "m-b", lambda p: GOOD)],
        CONTRACT, recorder=Recorder(path))
    row = load(path)[0]
    assert token not in path.read_text() and row["error"] == "RuntimeError"
    assert row["answer"] is None


def test_the_file_is_created_owner_only(tmp_path):
    path = tmp_path / "nested" / "dir" / "r.jsonl"
    old = os.umask(0)
    try:
        append_line(path, {"a": 1})
    finally:
        os.umask(old)
    assert load(path) == [{"a": 1}]
    if sys.platform != "win32":   # Windows has no owner-only mode bits
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.skipif(not hasattr(os, "fchmod"), reason="POSIX permissions")
def test_an_existing_loose_file_is_made_owner_only(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text("")
    path.chmod(0o644)
    Recorder(path).record({"prompt": "p", "answer": "a"})
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert len(load(path)) == 1


@pytest.mark.skipif(not hasattr(os, "fchmod"), reason="POSIX permissions")
def test_devices_are_never_chmodded():
    before = stat.S_IMODE(os.stat(os.devnull).st_mode)
    append_line(os.devnull, {"a": 1})
    assert stat.S_IMODE(os.stat(os.devnull).st_mode) == before


def test_recording_can_be_turned_off(tmp_path):
    path = tmp_path / "r.jsonl"
    run("t", two_rungs(), CONTRACT, recorder=Recorder(path, enabled=False))
    assert not path.exists()


def test_load_skips_broken_lines(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text('{"ok": true}\nnot json\n[1]\n\n{"ok": false}\n', encoding="utf-8")
    assert load(path) == [{"ok": True}, {"ok": False}]
    with open(path, "ab") as handle:
        handle.write(b'\xff\xfe{"broken\n{"ok": null}\n')
    assert load(path)[-1] == {"ok": None}


WRITER = textwrap.dedent("""
    import sys
    from model_ladder.records import append_line
    path, who = sys.argv[1], sys.argv[2]
    for i in range(200):
        append_line(path, {"who": who, "i": i, "pad": who * 9000})
""")


def test_concurrent_appends_from_several_processes_never_interleave(tmp_path):
    path = tmp_path / "r.jsonl"
    procs = [subprocess.Popen([sys.executable, "-c", WRITER, str(path), who])
             for who in "abcd"]
    assert all(p.wait(timeout=60) == 0 for p in procs)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 800
    rows = [json.loads(line) for line in lines]   # any interleaving would break a line
    for who in "abcd":
        mine = [r["i"] for r in rows if r["who"] == who]
        assert mine == list(range(200))
        assert all(r["pad"] == who * 9000 for r in rows if r["who"] == who)


def make_records(path):
    rec = Recorder(path)
    # classify: two runs served cheap, one needs the step up
    for i, answer in enumerate((GOOD, GOOD, "junk")):
        run(f"q{i}", two_rungs(answer), CONTRACT, job="classify", recorder=rec)
    # extract: always climbs
    run("extract this", two_rungs("nope"), CONTRACT, job="extract", recorder=rec)
    return load(path)


def test_summary_per_job_rung_and_model(tmp_path):
    rows = make_records(tmp_path / "r.jsonl")
    table = {(r["job"], r["rung"]): r for r in summary(rows)}
    small = table[("classify", "small")]
    assert (small["attempts"], small["passed"], small["pass_rate"]) == (3, 2, 0.667)
    assert small["fallback_rate"] == 0.0 and small["training_pool"] == 2
    assert small["grades"] == {"1.0": 2, "None": 1}
    medium = table[("classify", "medium")]
    assert (medium["attempts"], medium["fallback_rate"], medium["training_pool"]) == (1, 1.0, 1)
    assert [r["rung"] for r in summary(rows) if r["job"] == "classify"] == ["small", "medium"]

    jobs = {j["job"]: j for j in job_summary(rows)}
    assert jobs["classify"] == {"job": "classify", "runs": 3, "solved": 3,
                                "first_rung_share": 0.667,
                                "served_by": {"small": 2, "medium": 1}}
    assert jobs["extract"]["first_rung_share"] == 0.0


def test_export_writes_chat_examples_with_filters(tmp_path):
    rows = make_records(tmp_path / "r.jsonl")
    out = tmp_path / "train" / "classify.jsonl"
    count = export(rows, out, job="classify", system="You label text.")
    examples = [json.loads(line) for line in out.read_text().splitlines()]
    assert count == len(examples) == 3
    if sys.platform != "win32":   # Windows has no owner-only mode bits
        assert stat.S_IMODE(out.stat().st_mode) == 0o600
    roles = [m["role"] for m in examples[0]["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert all(e["messages"][2]["content"] == GOOD for e in examples)

    assert export(rows, tmp_path / "all.jsonl") == 4
    assert export(rows + rows, tmp_path / "dup.jsonl") == 4    # duplicate pairs collapse
    no_system = json.loads((tmp_path / "all.jsonl").read_text().splitlines()[0])
    assert [m["role"] for m in no_system["messages"]] == ["user", "assistant"]
    assert export(rows, tmp_path / "hi.jsonl", min_grade=2.0) == 0
    assert export(rows, tmp_path / "none.jsonl", job="missing") == 0


def test_export_skips_truncated_and_failed_rows(tmp_path):
    rows = [
        {"ok": True, "truncated": True, "prompt": "p1", "answer": "a1", "job": "j"},
        {"ok": False, "truncated": False, "prompt": "p2", "answer": "a2", "job": "j"},
        {"ok": True, "truncated": False, "prompt": "p3", "answer": "a3", "job": "j",
         "grade": None},
    ]
    assert export(rows, tmp_path / "o.jsonl") == 1
    assert export(rows, tmp_path / "o.jsonl", min_grade=0) == 0


def test_export_scrubs_again_so_raw_rows_cannot_leak(tmp_path):
    token = fake_token()
    rows = [{"ok": True, "truncated": False, "job": "j",
             "prompt": "use " + token + " and ticket INT-42", "answer": "done " + token}]
    out = tmp_path / "o.jsonl"
    assert export(rows, out, extra_patterns=[r"INT-\d+"]) == 1
    text = out.read_text()
    assert token not in text and "INT-42" not in text and "[redacted]" in text


@pytest.mark.skipif(not hasattr(os, "fchmod"), reason="POSIX permissions")
def test_export_over_an_existing_loose_file_makes_it_owner_only(tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text("old\n")
    out.chmod(0o644)
    export([{"ok": True, "prompt": "p", "answer": "a"}], out)
    assert stat.S_IMODE(out.stat().st_mode) == 0o600 and "old" not in out.read_text()


@pytest.mark.parametrize("bad", [0, -5])
def test_recorder_needs_a_positive_limit(tmp_path, bad):
    with pytest.raises(ValueError):
        Recorder(Path(tmp_path) / "r.jsonl", max_chars=bad)
