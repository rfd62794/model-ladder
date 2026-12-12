"""The command line: demo, summary and export end to end, no network."""

import json

from model_ladder.cli import main


def test_demo_summary_and_export(tmp_path, capsys):
    records = tmp_path / "records.jsonl"
    assert main(["demo", "--records", str(records)]) == 0
    demo_out = capsys.readouterr().out
    assert "stepped up" in demo_out and "first_rung_share" in demo_out
    assert "hunter2" not in records.read_text(encoding="utf-8")

    assert main(["summary", str(records), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    jobs = {j["job"]: j for j in data["jobs"]}
    assert jobs["sentiment"]["runs"] == 5 and jobs["sentiment"]["solved"] == 5
    assert {r["rung"] for r in data["rungs"]} == {"small", "medium"}

    out = tmp_path / "train.jsonl"
    assert main(["export", str(records), "--job", "sentiment", "--out", str(out),
                 "--min-grade", "0.8"]) == 0
    assert "wrote 2 example(s)" in capsys.readouterr().out
    lines = out.read_text().splitlines()
    assert len(lines) == 2 and all("messages" in json.loads(line) for line in lines)


def test_summary_of_a_missing_file_is_a_clean_error(tmp_path, capsys):
    assert main(["summary", str(tmp_path / "nope.jsonl")]) == 2
    assert "model-ladder:" in capsys.readouterr().err


def test_summary_of_an_empty_file(tmp_path, capsys):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    assert main(["summary", str(path)]) == 0
    assert "no records" in capsys.readouterr().out


def test_export_takes_extra_scrub_patterns(tmp_path, capsys):
    records = tmp_path / "r.jsonl"
    records.write_text(json.dumps({"ok": True, "prompt": "ticket INT-9 please",
                                   "answer": "ok", "job": "j"}) + "\n")
    out = tmp_path / "o.jsonl"
    assert main(["export", str(records), "--out", str(out),
                 "--scrub-pattern", r"INT-\d+"]) == 0
    assert "INT-9" not in out.read_text() and "[redacted]" in out.read_text()


def test_a_closed_pipe_is_not_a_crash(tmp_path):
    import subprocess
    import sys
    records = tmp_path / "r.jsonl"
    rows = [{"job": f"job-{i:05d}", "run": str(i), "rung": "small", "tier": "free",
             "model": "m", "ok": True, "step": 0} for i in range(3000)]
    records.write_text("".join(json.dumps(r) + "\n" for r in rows))   # > a pipe buffer
    code = "import sys; from model_ladder.cli import main; sys.exit(main(sys.argv[1:]))"
    proc = subprocess.Popen([sys.executable, "-c", code, "summary", str(records)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    proc.stdout.read(10)
    proc.stdout.close()
    err = proc.stderr.read().decode()
    assert proc.wait(timeout=30) == 0 and "Traceback" not in err
