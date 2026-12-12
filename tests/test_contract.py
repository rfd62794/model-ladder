"""Contracts: normalising what a validator returns, the JSON helper, and the
duck-typed pydantic adapter."""

import json

import pytest

from model_ladder.contract import Verdict, check, json_contract, non_empty, pydantic_contract


@pytest.mark.parametrize("out, expected", [
    (True, (True, "", None)),
    (False, (False, "contract returned False", None)),
    ((True, "fine"), (True, "fine", None)),
    ((False, ""), (False, "contract failed", None)),
    ((True, "", 4), (True, "", 4)),
    (Verdict(True, "", 0.5), (True, "", 0.5)),
])
def test_check_normalises_return_shapes(out, expected):
    assert tuple(check(lambda a: out, "x")) == expected


@pytest.mark.parametrize("out", ["yes", None, (True,), (True, "", "A")])
def test_check_refuses_odd_returns(out):
    verdict = check(lambda a: out, "x")
    assert not verdict.ok and verdict.reason


def test_non_empty():
    assert non_empty("x").ok and not non_empty(" \n").ok


SCHEMA = json_contract({"label": str, "score": float, "tags": list, "n": int},
                       enums={"label": {"spam", "ham"}},
                       grade=lambda obj: obj["score"])


def answer(**over):
    obj = {"label": "ham", "score": 0.8, "tags": [], "n": 3}
    obj.update(over)
    return json.dumps(obj)


def test_json_contract_passes_and_grades():
    assert SCHEMA(answer()) == Verdict(True, "", 0.8)


def test_json_contract_accepts_a_fenced_answer():
    assert SCHEMA("```json\n" + answer() + "\n```").ok
    assert SCHEMA("```\n" + answer() + "\n```").ok


def test_json_accepts_an_int_where_a_float_is_expected():
    assert SCHEMA(answer(score=1)).ok


@pytest.mark.parametrize("text, reason", [
    ("nope", "not JSON"),
    ("[1, 2]", "expected a JSON object"),
    (json.dumps({"label": "ham"}), "missing key 'score'"),
    (answer(label="eggs"), "expected one of"),
    (answer(score="high"), "'score' should be float"),
    (answer(n=True), "'n' should be int"),
    (answer(n=2.5), "'n' should be int"),
])
def test_json_contract_failures_say_why(text, reason):
    verdict = SCHEMA(text)
    assert not verdict.ok and reason in verdict.reason


def test_json_contract_takes_type_tuples():
    contract = json_contract({"v": (str, type(None))})
    assert contract('{"v": null}').ok and contract('{"v": "x"}').ok
    assert "str/NoneType" in contract('{"v": 1}').reason


class FakeModel:
    """Stands in for a pydantic 2 model: only model_validate_json matters."""

    def __init__(self, label):
        self.label = label

    @classmethod
    def model_validate_json(cls, text):
        data = json.loads(text)
        if "label" not in data:
            raise ValueError("1 validation error\nlabel: field required")
        return cls(data["label"])


class FakeV1Model:
    @classmethod
    def parse_raw(cls, text):
        return json.loads(text)


def test_pydantic_contract_by_duck_typing():
    contract = pydantic_contract(FakeModel, grade=lambda m: 1.0 if m.label == "ham" else 0.0)
    assert contract('{"label": "ham"}') == Verdict(True, "", 1.0)
    bad = contract("{}")
    assert not bad.ok and bad.reason == "ValueError: 1 validation error"
    assert pydantic_contract(FakeV1Model)('{"a": 1}').ok


def test_pydantic_contract_rejects_non_models():
    with pytest.raises(TypeError):
        pydantic_contract(object)
