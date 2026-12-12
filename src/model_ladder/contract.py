"""Output contracts: how the ladder decides whether an answer is good enough.

A contract is any callable `contract(answer: str)` that returns one of:

- a Verdict / 3-tuple `(ok, reason, grade)`
- a 2-tuple `(ok, reason)`
- a plain bool

`grade` is an optional number, higher is better (0-1, 1-5, whatever you
like, as long as one job uses one scale). It feeds the grade distribution in
summaries and the `min_grade` filter on export. A contract that raises
counts as a failed check, not a crash.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple

Contract = Callable[[str], Any]


class Verdict(NamedTuple):
    ok: bool
    reason: str = ""
    grade: float | None = None


def check(contract: Contract, answer: str) -> Verdict:
    """Run `contract` on `answer` and normalise what it returns."""
    try:
        out = contract(answer)
    except Exception as exc:
        return Verdict(False, f"contract raised {type(exc).__name__}: {exc}", None)
    if isinstance(out, bool):
        return Verdict(out, "" if out else "contract returned False", None)
    if isinstance(out, tuple) and 2 <= len(out) <= 3:
        ok, reason = bool(out[0]), str(out[1] or "")
        grade = out[2] if len(out) == 3 else None
        if grade is not None and (isinstance(grade, bool) or not isinstance(grade, int | float)):
            return Verdict(False, f"contract grade must be a number, got {grade!r}", None)
        if not ok and not reason:
            reason = "contract failed"
        return Verdict(ok, reason, grade)
    return Verdict(False, f"contract returned {type(out).__name__}, expected (ok, reason, grade)")


def non_empty(answer: str) -> Verdict:
    """The default contract: any answer that is not blank."""
    return Verdict(True) if answer.strip() else Verdict(False, "empty answer")


def _strip_fence(text: str) -> str:
    """Models often wrap JSON in a ``` or ```json fence; take what is inside."""
    body = text.strip()
    if body.startswith("```") and body.endswith("```") and len(body) >= 6:
        body = body[3:-3]
        first, _, rest = body.partition("\n")
        if first.strip().isalpha() or not first.strip():
            body = rest
    return body.strip()


def _type_ok(value: Any, expected: type | tuple[type, ...]) -> bool:
    types = expected if isinstance(expected, tuple) else (expected,)
    if isinstance(value, bool) and bool not in types:
        return False  # True is an int in Python, but not a JSON number
    if float in types and isinstance(value, int) and not isinstance(value, bool):
        return True   # JSON does not tell 1 from 1.0
    return isinstance(value, types)


def json_contract(
    required: Mapping[str, type | tuple[type, ...]] | None = None,
    *,
    enums: Mapping[str, Iterable[Any]] | None = None,
    grade: Callable[[dict], float | None] | None = None,
) -> Contract:
    """A contract for answers that must be one JSON object.

    `required` maps key -> type (or tuple of types) using plain Python
    types: str, int, float, bool, list, dict, type(None). `enums` maps
    key -> allowed values. `grade(obj)` may score a passing object.

        verdict = json_contract({"label": str, "score": float},
                                enums={"label": {"spam", "ham"}})
    """
    required = dict(required or {})
    allowed = {k: frozenset(v) for k, v in (enums or {}).items()}

    def contract(answer: str) -> Verdict:
        try:
            obj = json.loads(_strip_fence(answer))
        except ValueError as exc:
            return Verdict(False, f"not JSON: {exc.msg} at char {exc.pos}")
        if not isinstance(obj, dict):
            return Verdict(False, f"expected a JSON object, got {type(obj).__name__}")
        for key, expected in required.items():
            if key not in obj:
                return Verdict(False, f"missing key {key!r}")
            if not _type_ok(obj[key], expected):
                want = getattr(expected, "__name__", None) or "/".join(
                    t.__name__ for t in expected)
                return Verdict(False, f"key {key!r} should be {want}, "
                                      f"got {type(obj[key]).__name__}")
        for key, values in allowed.items():
            if key in obj and obj[key] not in values:
                return Verdict(False, f"key {key!r} has {obj[key]!r}, "
                                      f"expected one of {sorted(map(repr, values))}")
        return Verdict(True, "", grade(obj) if grade else None)

    return contract


def pydantic_contract(model: Any, *,
                      grade: Callable[[Any], float | None] | None = None) -> Contract:
    """A contract from a pydantic model class, by duck typing only: anything
    with `model_validate_json` (pydantic 2) or `parse_raw` (pydantic 1)
    works. pydantic is not a dependency of this package."""
    validate = getattr(model, "model_validate_json", None) or getattr(model, "parse_raw", None)
    if validate is None:
        raise TypeError(f"{model!r} has neither model_validate_json nor parse_raw")

    def contract(answer: str) -> Verdict:
        try:
            obj = validate(_strip_fence(answer))
        except Exception as exc:
            first = str(exc).strip().splitlines()[:1]
            return Verdict(False, f"{type(exc).__name__}: {first[0] if first else ''}".strip())
        return Verdict(True, "", grade(obj) if grade else None)

    return contract

