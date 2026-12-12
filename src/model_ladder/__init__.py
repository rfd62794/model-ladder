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

__version__ = "0.1.0"

__all__ = [
    "TIERS",
    "Attempt",
    "ContractError",
    "GuardRefusal",
    "Ladder",
    "LadderError",
    "LadderFailed",
    "Result",
    "Rung",
    "RungTimeout",
    "Verdict",
    "json_contract",
    "non_empty",
    "pydantic_contract",
    "run",
]
