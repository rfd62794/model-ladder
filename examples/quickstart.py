"""A runnable model-ladder example with no network and no API keys.

The two "models" below are plain functions. In real use each `call` wraps
an SDK client, an HTTP request or a CLI, for example:

    def call_small(prompt: str) -> str:
        return client.messages.create(model="...", ...).content[0].text
"""

import json
import tempfile
from pathlib import Path

from model_ladder import LadderFailed, Recorder, Rung, json_contract, run, summary
from model_ladder.records import load


def call_small(prompt: str) -> str:
    # A cheap model that sometimes forgets the format.
    if "invoice" in prompt:
        return "Sure! The total looks like about 42 dollars."
    return json.dumps({"kind": "note", "priority": 1})


def call_medium(prompt: str) -> str:
    # A stronger model that follows the format.
    kind = "invoice" if "invoice" in prompt else "note"
    return json.dumps({"kind": kind, "priority": 2})


rungs = [
    Rung("small", "free", "small-model-v1", call_small, timeout=30),
    Rung("medium", "cheap", "medium-model-v1", call_medium, timeout=60),
]
contract = json_contract({"kind": str, "priority": int},
                         enums={"kind": {"note", "invoice", "receipt"}})
records = Path(tempfile.mkdtemp()) / "attempts.jsonl"
recorder = Recorder(records)

for text in ["buy milk", "invoice 1043 from a supplier", "call the plumber"]:
    try:
        result = run(f"Classify as JSON: {text}", rungs, contract,
                     job="triage", recorder=recorder)
    except LadderFailed as exc:
        print("no rung passed:", exc)
        continue
    print(f"{text!r:35} -> {result.answer}  (served by {result.rung.name})")
    for line in result.failures:
        print("    stepped up because", line)

for row in summary(load(records)):
    print(row["rung"], "pass rate", row["pass_rate"], "training pool", row["training_pool"])
