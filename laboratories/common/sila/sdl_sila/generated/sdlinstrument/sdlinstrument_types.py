"""SiLA 2 interface of the emulated instruments."""

from __future__ import annotations
from typing import NamedTuple


class QueryOperation_Responses(NamedTuple):
    Known: bool
    Finished: bool
    Succeeded: bool
    SampleConsumed: bool
    InstrumentFit: bool
    ActualStartMinute: float
    ActualEndMinute: float
    ResultPayload: str


class RunOperation_Responses(NamedTuple):
    ActualStartMinute: float
    ActualEndMinute: float
    Succeeded: bool
    SampleConsumed: bool
    InstrumentFit: bool
    ResultPayload: str
