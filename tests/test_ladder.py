"""Climbing: order validation, collapse, step-up on each failure kind, budget
and guard stops, and single-rung parity with a plain call."""

import json
import threading
import time

import pytest

from model_ladder import (
    ContractError,
    GuardRefusal,
    Ladder,
    LadderError,
    LadderFailed,
    Rung,
    RungTimeout,
    json_contract,
    run,
)

GOOD = json.dumps({"label": "ham"})
CONTRACT = json_contract({"label": str}, enums={"label": {"spam", "ham"}})


def rung(name, tier, answer=GOOD, model=None, calls=None, **kw):
    def call(prompt):
        if calls is not None:
            calls.append(name)
        if isinstance(answer, BaseException):
            raise answer
        return answer(prompt) if callable(answer) else answer
    return Rung(name, tier, model or f"model-{name}", call, **kw)


# --- the ladder shape ------------------------------------------------------------

@pytest.mark.parametrize("tiers", [
    ["cheap", "free"],
    ["cheap", "cheap"],
    ["free", "strong", "cheap"],
])
def test_rungs_must_strictly_climb(tiers):
    rungs = [rung(f"r{i}", t) for i, t in enumerate(tiers)]
    with pytest.raises(LadderError, match="climb"):
        Ladder(rungs, allow_strong=True)


def test_unknown_tier_and_bad_timeout_are_refused():
    with pytest.raises(LadderError, match="tier"):
        rung("x", "premium")
    with pytest.raises(LadderError, match="timeout"):
        rung("x", "free", timeout=0)
    with pytest.raises(LadderError, match="at least one"):
        Ladder([])


def test_rungs_on_the_same_model_collapse_into_the_cheaper_one():
    ladder = Ladder([rung("a", "free", model="m1"), rung("b", "cheap", model="m1"),
                     rung("c", "strong", model="m2")], allow_strong=True)
    assert [r.name for r in ladder] == ["a", "c"]
    assert any("same model as a" in s for s in ladder.skipped)


def test_strong_tier_needs_explicit_permission():
    rungs = [rung("a", "free"), rung("b", "cheap"), rung("c", "strong")]
    assert [r.name for r in Ladder(rungs)] == ["a", "b"]
    assert [r.name for r in Ladder(rungs, allow_strong=True)] == ["a", "b", "c"]
    with pytest.raises(LadderError, match="no rungs left"):
        Ladder([rung("c", "strong")])


def test_a_plain_list_never_reaches_strong_by_default():
    calls = []
    rungs = [rung("a", "cheap", "", calls=calls), rung("b", "strong", calls=calls)]
    with pytest.raises(LadderFailed) as info:
        run("t", rungs, CONTRACT)
    assert calls == ["a"] and any("strong tier" in s for s in info.value.result.skipped)
    assert run("t", rungs, CONTRACT, allow_strong=True).rung.name == "b"


def test_the_exception_type_does_not_depend_on_allow_strong():
    # Two rungs given: a failure is LadderFailed whether or not strong was dropped,
    # so one `except LadderFailed` covers both settings.
    rungs = [rung("a", "cheap", ConnectionError("down")), rung("b", "strong", "")]
    for allow in (False, True):
        with pytest.raises(LadderFailed):
            run("t", rungs, CONTRACT, allow_strong=allow)


# --- climbing ------------------------------------------------------------------------

def test_a_passing_cheap_answer_never_spends_the_next_rung():
    calls = []
    result = run("t", [rung("a", "free", calls=calls), rung("b", "cheap", calls=calls)], CONTRACT)
    assert result.ok and result.answer == GOOD and result.rung.name == "a"
    assert calls == ["a"] and len(result.attempts) == 1


@pytest.mark.parametrize("bad, kind", [
    ("not json at all", "not JSON"),
    (json.dumps({"label": "maybe"}), "expected one of"),
    (ConnectionError("provider reset"), "ConnectionError: provider reset"),
    (RungTimeout("slow"), "RungTimeout: slow"),
])
def test_each_failure_kind_steps_up(bad, kind):
    calls = []
    result = run("t", [rung("a", "free", bad, calls=calls), rung("b", "cheap", calls=calls)],
                 CONTRACT)
    assert calls == ["a", "b"] and result.rung.name == "b"
    first = result.attempts[0]
    assert not first.ok and kind in first.reason


def test_a_real_timeout_steps_up_without_waiting_for_the_slow_call():
    release = threading.Event()

    def slow(prompt):
        release.wait(5)
        return GOOD
    started = time.monotonic()
    result = run("t", [Rung("a", "free", "m-a", slow, timeout=0.05), rung("b", "cheap")],
                 CONTRACT)
    release.set()
    assert result.rung.name == "b" and time.monotonic() - started < 2
    assert result.attempts[0].error == "RungTimeout"


def test_a_non_text_answer_is_a_failed_rung():
    result = run("t", [rung("a", "free", lambda p: {"label": "ham"}), rung("b", "cheap")],
                 CONTRACT)
    assert "not text" in result.attempts[0].reason and result.rung.name == "b"


def test_every_rung_failing_names_each_rung_and_keeps_the_best_failure():
    graded = json_contract({"label": str}, enums={"label": {"x"}}, grade=lambda o: 1.0)

    def scored(answer):  # failing answers can still carry a grade
        ok, reason, _ = graded(answer)
        return ok, reason, len(answer) / 100

    with pytest.raises(LadderFailed, match=r"every rung failed: a .*; b ") as info:
        run("t", [rung("a", "free", '{"label": "long answer"}'),
                  rung("b", "cheap", '{"label": "s"}')], scored)
    result = info.value.result
    assert not result.ok and result.stopped_by == "exhausted" and len(result.attempts) == 2
    assert result.best_failure.rung == "a"


def test_the_default_contract_is_non_empty():
    result = run("t", [rung("a", "free", "   "), rung("b", "cheap", "fine")])
    assert result.answer == "fine" and result.attempts[0].reason == "empty answer"


def test_a_contract_that_raises_is_a_failed_check_not_a_crash():
    def broken(answer):
        raise KeyError("oops")
    with pytest.raises(LadderFailed, match="contract raised KeyError"):
        run("t", [rung("a", "free"), rung("b", "cheap")], broken)


# --- budget and guard ------------------------------------------------------------

def test_the_budget_is_asked_before_each_step_up_and_can_stop_the_climb():
    calls, asked = [], []

    def budget(next_rung, attempts):
        asked.append((next_rung.name, len(attempts)))
        return "daily cap reached"
    with pytest.raises(LadderFailed, match="budget refused before b: daily cap reached") as info:
        run("t", [rung("a", "free", "nope", calls=calls), rung("b", "cheap", calls=calls)],
            CONTRACT, budget)
    assert calls == ["a"] and asked == [("b", 1)]
    assert info.value.result.stopped_by == "budget"
    assert info.value.result.best_failure.answer == "nope"


@pytest.mark.parametrize("verdict, allowed", [(True, True), (None, True), (False, False),
                                              ("too pricey", False)])
def test_budget_return_values(verdict, allowed):
    rungs = [rung("a", "free", ""), rung("b", "cheap")]
    if allowed:
        assert run("t", rungs, CONTRACT, lambda r, a: verdict).rung.name == "b"
    else:
        with pytest.raises(LadderFailed, match="budget refused"):
            run("t", rungs, CONTRACT, lambda r, a: verdict)


def test_the_budget_is_never_asked_before_the_first_rung():
    def budget(next_rung, attempts):
        raise AssertionError("asked too early")
    assert run("t", [rung("a", "free"), rung("b", "cheap")], CONTRACT, budget).ok


def test_a_guard_refusal_stops_the_climb_at_once():
    calls = []
    with pytest.raises(LadderFailed, match="guard refused at a: private repo") as info:
        run("t", [rung("a", "free", GuardRefusal("private repo"), calls=calls),
                  rung("b", "cheap", calls=calls)], CONTRACT)
    assert calls == ["a"]
    assert info.value.result.stopped_by == "guard"
    assert isinstance(info.value.__cause__, GuardRefusal)


# --- single rung parity ----------------------------------------------------------

def test_a_single_rung_raises_the_plain_calls_own_exception():
    err = ConnectionError("reset by peer")
    with pytest.raises(ConnectionError) as info:
        run("t", [rung("a", "cheap", err)], CONTRACT)
    assert info.value is err and str(info.value) == "reset by peer"


def test_a_single_rung_contract_failure_raises_contract_error_with_the_reason():
    with pytest.raises(ContractError) as info:
        run("t", [rung("a", "cheap", "{}")], CONTRACT)
    assert str(info.value) == "missing key 'label'"


def test_a_single_rung_success_returns_the_answer():
    result = run("hello", [rung("a", "cheap", lambda p: p.upper())])
    assert result.answer == "HELLO" and result.rung.name == "a"


def test_a_ladder_collapsed_to_one_rung_still_raises_ladder_failed():
    ladder = Ladder([rung("a", "free", ValueError("bad input"), model="same"),
                     rung("b", "cheap", model="same")])
    assert len(ladder) == 1 and ladder.given == 2
    with pytest.raises(LadderFailed, match="bad input"):
        run("t", ladder, CONTRACT)


def test_a_one_rung_ladder_object_keeps_plain_call_parity():
    with pytest.raises(ValueError, match=r"^bad input$"):
        run("t", Ladder([rung("a", "free", ValueError("bad input"))]), CONTRACT)


def test_a_budget_check_that_raises_stops_the_climb_and_propagates():
    calls = []

    def budget(next_rung, attempts):
        raise RuntimeError("billing api down")
    with pytest.raises(RuntimeError, match="billing api down"):
        run("t", [rung("a", "free", "", calls=calls), rung("b", "cheap", calls=calls)],
            CONTRACT, budget)
    assert calls == ["a"]


def test_a_timed_rung_sees_the_callers_context_variables():
    import contextvars
    request_id = contextvars.ContextVar("request_id", default="unset")
    request_id.set("req-7")
    result = run("t", [Rung("a", "free", "m-a", lambda p: request_id.get(), timeout=5)])
    assert result.answer == "req-7"


def test_a_late_answer_from_a_timed_out_rung_is_ignored():
    release, finished = threading.Event(), threading.Event()

    def slow(prompt):
        release.wait(5)
        finished.set()
        return GOOD
    result = run("t", [Rung("a", "free", "m-a", slow, timeout=0.05),
                       rung("b", "cheap", json.dumps({"label": "spam"}))], CONTRACT)
    release.set()
    assert finished.wait(5)
    assert result.rung.name == "b" and json.loads(result.answer)["label"] == "spam"
    assert len(result.attempts) == 2 and result.attempts[0].answer is None


def test_keyboard_interrupt_is_not_swallowed():
    with pytest.raises(KeyboardInterrupt):
        run("t", [rung("a", "free", KeyboardInterrupt()), rung("b", "cheap")], CONTRACT)


# --- recorder hook ---------------------------------------------------------------

class ListRecorder:
    def __init__(self):
        self.rows = []

    def record(self, row):
        self.rows.append(row)


def test_the_recorder_sees_every_attempt_with_one_run_id():
    rec = ListRecorder()
    result = run("TASK", [rung("a", "free", "junk"), rung("b", "cheap")], CONTRACT,
                 job="classify", recorder=rec)
    assert [(r["rung"], r["ok"], r["step"]) for r in rec.rows] == [("a", False, 0),
                                                                  ("b", True, 1)]
    assert {r["run"] for r in rec.rows} == {result.run_id}
    assert all(r["job"] == "classify" and r["prompt"] == "TASK" for r in rec.rows)


def test_a_broken_recorder_never_fails_the_run():
    class Broken:
        def record(self, row):
            raise OSError("disk full")
    assert run("t", [rung("a", "free")], CONTRACT, recorder=Broken()).ok
