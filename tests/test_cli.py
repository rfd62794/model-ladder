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
