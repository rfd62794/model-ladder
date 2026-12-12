"""The ladder itself: rungs, climbing, and the result of one run.

A rung is a callable that turns a prompt into text, plus a little metadata
(name, tier, model id). `run()` tries the cheapest rung, checks its answer
against a contract, and only steps up when the answer breaks the contract,
the call raises, or the call times out. Nothing here does any IO except
calling your rungs and, if you pass one, a recorder.
"""

from __future__ import annotations

import contextlib
import contextvars
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from model_ladder.contract import Contract, check, non_empty

TIERS = ("free", "cheap", "strong")


class LadderError(ValueError):
    """The ladder itself is malformed (bad tier, wrong order, nothing left)."""


class GuardRefusal(Exception):
    """Raise this from a rung to stop the climb at once.

    Use it when a provider (or your own guard in front of it) refuses on
    policy or privacy grounds: that is not a sign the model was too weak, so
    asking a stronger model the same thing is the wrong move."""


class ContractError(Exception):
    """A single-rung ladder got an answer that broke its contract."""


class RungTimeout(TimeoutError):
    """A rung did not answer within its timeout."""


class LadderFailed(Exception):
    """Every rung that ran failed, or the climb was stopped. `.result` holds
    every attempt and the best failed answer."""

    def __init__(self, message: str, result: Result):
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class Rung:
    """One step on the ladder.

    `call(prompt) -> str` can wrap any SDK, HTTP client or CLI. `timeout` is
    in seconds. `cost_hint` is free-form (for example dollars per call) and
    is only carried along for your own budget check."""

    name: str
    tier: str
    model: str
    call: Callable[[str], str] = field(repr=False, compare=False)
    timeout: float | None = None
    cost_hint: float | None = None

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise LadderError(f"rung {self.name!r}: tier must be one of {TIERS}, got {self.tier!r}")
        if not self.name or not self.model:
            raise LadderError("a rung needs a name and a model id")
        if not callable(self.call):
            raise LadderError(f"rung {self.name!r}: call must be callable")
        if self.timeout is not None and self.timeout <= 0:
            raise LadderError(f"rung {self.name!r}: timeout must be positive")


class Ladder:
    """A validated, ordered list of rungs.

    - Tiers must strictly climb: free < cheap < strong, no repeats. A typo
      in the order must not silently change which model does the work, so a
      bad order is an error, not something we sort for you.
    - Two rungs on the same model collapse into the cheaper one: climbing
      would only ask the same model again.
    - Strong-tier rungs are dropped unless `allow_strong=True`, so a default
      ladder can never quietly spend on the most expensive model.

    Dropped rungs are listed in `.skipped` with the reason. `.given` is how
    many rungs you passed in, before any were dropped."""

    def __init__(self, rungs: Iterable[Rung], *, allow_strong: bool = False):
        rungs = list(rungs)
        self.given = len(rungs)
        if not rungs:
            raise LadderError("a ladder needs at least one rung")
        order = [TIERS.index(r.tier) for r in rungs]
        if any(b <= a for a, b in pairwise(order)):
            tiers = [r.tier for r in rungs]
            raise LadderError(
                f"rungs must climb {' < '.join(TIERS)} with no repeats, got {tiers}")
        self.skipped: list[str] = []
        kept: list[Rung] = []
        for rung in rungs:
            if rung.tier == "strong" and not allow_strong:
                self.skipped.append(f"{rung.name}: strong tier not allowed (allow_strong=False)")
                continue
            twin = next((k for k in kept if k.model == rung.model), None)
            if twin is not None:
                self.skipped.append(f"{rung.name}: same model as {twin.name} ({rung.model})")
                continue
            kept.append(rung)
        if not kept:
            raise LadderError("no rungs left after filtering: " + "; ".join(self.skipped))
        self.rungs: tuple[Rung, ...] = tuple(kept)

    def __iter__(self):
        return iter(self.rungs)

    def __len__(self) -> int:
        return len(self.rungs)

    def __repr__(self) -> str:
        names = " > ".join(f"{r.name}[{r.tier}]" for r in self.rungs)
        return f"Ladder({names})"


@dataclass
class Attempt:
    """One rung's try. `answer` is the raw text in memory (records hold a
    scrubbed copy). `error` is the exception class name, if one was raised."""

    step: int
    rung: str
    tier: str
    model: str
    ok: bool
    reason: str
    grade: float | None
    latency: float
    answer: str | None = None
    error: str | None = None

    def describe(self) -> str:
        return f"{self.rung} ({self.model}): {self.reason}"


@dataclass
class Result:
    """What a run produced.

    `run()` only *returns* a Result when an answer passed, so a returned
    Result always has `ok=True` with `answer` and `rung` set. A failed run
    raises LadderFailed instead; its `.result` is a Result with `ok=False`,
    `stopped_by` set and every attempt kept."""

    ok: bool
    answer: str | None
    rung: Rung | None
    attempts: list[Attempt]
    skipped: list[str]
    stopped_by: str | None = None   # "budget", "guard" or "exhausted" on failure
    run_id: str = ""

    @property
    def failures(self) -> list[str]:
        return [a.describe() for a in self.attempts if not a.ok]

    @property
    def best_failure(self) -> Attempt | None:
        """The failed attempt worth looking at first: the highest grade among
        failures that produced an answer, the later (stronger) one on a tie."""
        candidates = [a for a in self.attempts if not a.ok and a.answer is not None]
        if not candidates:
            return None
        return max(candidates, key=lambda a: (a.grade is not None, a.grade or 0.0, a.step))


def _call(rung: Rung, prompt: str) -> Any:
    """Call the rung, honouring its timeout. A timed-out call keeps running
    in a daemon thread (Python cannot kill a thread); its answer is ignored.
    The worker runs in a copy of the caller's context, so context variables
    (tracing spans, request ids) still reach the rung."""
    if rung.timeout is None:
        return rung.call(prompt)
    box: dict[str, Any] = {}
    context = contextvars.copy_context()

    def target() -> None:
        try:
            box["value"] = context.run(rung.call, prompt)
        except BaseException as exc:  # handed back to the caller's thread below
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True, name=f"model-ladder:{rung.name}")
    thread.start()
    thread.join(rung.timeout)
    if thread.is_alive():
        raise RungTimeout(f"{rung.name} timed out after {rung.timeout:g}s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _budget_allows(budget: Callable[..., Any], rung: Rung, attempts: list[Attempt]) -> str | None:
    """None when the budget lets the climb go on, else the refusal reason.
    The check may return True/None (go on), False (refuse) or a string
    (refuse, with that reason)."""
    verdict = budget(rung, list(attempts))
    if verdict is None or verdict is True:
        return None
    if isinstance(verdict, str) and verdict:
        return verdict
    return "budget refused"


def run(
    task: str,
    rungs: Ladder | Sequence[Rung],
    contract: Contract | None = None,
    budget: Callable[[Rung, list[Attempt]], Any] | None = None,
    *,
    job: str = "default",
    recorder: Any = None,
    allow_strong: bool = False,
) -> Result:
    """Run `task` (the prompt) up the ladder and return the first answer that
    passes `contract`.

    - `rungs`: a Ladder, or a plain list that is turned into one (with
      `allow_strong` passed through).
    - `contract(answer) -> (ok, reason, grade)`; defaults to "non-empty".
    - `budget(next_rung, attempts_so_far)` is asked before every step up
      (never before the first rung); a refusal stops the climb.
    - A rung raising GuardRefusal stops the climb at once.
    - A budget check that itself raises is not caught: its exception comes
      straight out of `run()` and no further rung is tried.
    - `recorder`: anything with a `.record(row: dict)` method, such as
      records.Recorder. A recorder failure never fails the run.

    Success returns a Result. Failure never returns; it raises:

    - built from two or more rungs: LadderFailed, whose `.result` holds every
      attempt. This holds even when filtering (allow_strong, same model) left
      only one rung, so your `except` clause does not depend on settings.
    - built from exactly one rung: exactly what a plain call would raise,
      the rung's own exception or ContractError(reason)."""
    ladder = rungs if isinstance(rungs, Ladder) else Ladder(rungs, allow_strong=allow_strong)
    contract = contract or non_empty
    run_id = uuid.uuid4().hex
    # Decided by what the caller passed in, not by what survived filtering.
    single = ladder.given == 1
    attempts: list[Attempt] = []
    stopped_by = "exhausted"
    note = ""
    cause: BaseException | None = None

    for step, rung in enumerate(ladder):
        if step > 0 and budget is not None:
            refusal = _budget_allows(budget, rung, attempts)
            if refusal:
                stopped_by, note = "budget", f"budget refused before {rung.name}: {refusal}"
                break
        started = time.monotonic()
        answer: str | None = None
        grade: float | None = None
        error: str | None = None
        raised: BaseException | None = None
        try:
            value = _call(rung, task)
            if not isinstance(value, str):
                ok, reason = False, f"answer is not text (got {type(value).__name__})"
            else:
                answer = value
                ok, reason, grade = check(contract, value)
        except Exception as exc:
            ok, raised, error = False, exc, type(exc).__name__
            reason = f"{error}: {exc}" if str(exc) else error
        attempt = Attempt(step=step, rung=rung.name, tier=rung.tier, model=rung.model, ok=ok,
                          reason="passed" if ok else reason, grade=grade,
                          latency=round(time.monotonic() - started, 4),
                          answer=answer, error=error)
        attempts.append(attempt)
        _record(recorder, run_id, job, task, attempt)

        if ok:
            return Result(True, answer, rung, attempts, list(ladder.skipped), None, run_id)
        if single:
            if raised is not None:
                raise raised
            raise ContractError(reason)
        if isinstance(raised, GuardRefusal):
            stopped_by, note, cause = "guard", f"guard refused at {rung.name}: {raised}", raised
            break

    result = Result(False, None, None, attempts, list(ladder.skipped), stopped_by, run_id)
    parts = ([note] if note else []) + result.failures
    head = "every rung failed" if stopped_by == "exhausted" else "climb stopped"
    raise LadderFailed(f"{head}: " + "; ".join(parts), result) from cause


def _record(recorder: Any, run_id: str, job: str, prompt: str, attempt: Attempt) -> None:
    if recorder is None:
        return
    row = {"run": run_id, "step": attempt.step, "job": job, "rung": attempt.rung,
           "tier": attempt.tier, "model": attempt.model, "prompt": prompt,
           "answer": attempt.answer, "ok": attempt.ok, "reason": attempt.reason,
           "grade": attempt.grade, "latency": attempt.latency, "error": attempt.error}
    # A full disk or a broken recorder must never fail the work itself.
    with contextlib.suppress(Exception):
        recorder.record(row)
