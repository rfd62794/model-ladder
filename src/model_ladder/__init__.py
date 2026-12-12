"""model-ladder: cheapest model first, step up only when the answer is not good enough."""

from model_ladder.contract import Verdict, json_contract, non_empty, pydantic_contract
from model_ladder.ladder import (
    TIERS,
    Attempt,
    ContractError,
    GuardRefusal,
    Ladder,
    LadderError,
    LadderFailed,
    Result,
    Rung,
    RungTimeout,
    run,
)
from model_ladder.records import Recorder, export, job_summary, load, summary
from model_ladder.scrub import scrub

__version__ = "0.1.0"

__all__ = [
    "TIERS",
    "Attempt",
    "ContractError",
    "GuardRefusal",
    "Ladder",
    "LadderError",
    "LadderFailed",
    "Recorder",
    "Result",
    "Rung",
    "RungTimeout",
    "Verdict",
    "export",
    "job_summary",
    "json_contract",
    "load",
    "non_empty",
    "pydantic_contract",
    "run",
    "scrub",
    "summary",
]
