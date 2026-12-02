"""SiLA 2 interface of the emulated instruments."""

from __future__ import annotations
from typing import Optional
from sila2.framework.errors.defined_execution_error import DefinedExecutionError
from laboratories.common.sila.sdl_sila.generated.sdlinstrument.sdlinstrument_feature import (
    SDLInstrumentFeature,
)


class InstrumentBusy(DefinedExecutionError):

    def __init__(self, message: Optional[str] = None):
        if message is None:
            message = "The instrument is already executing an operation and did not take this one."
        super().__init__(
            SDLInstrumentFeature.defined_execution_errors["InstrumentBusy"], message=message
        )


class OperationTypeNotSupported(DefinedExecutionError):

    def __init__(self, message: Optional[str] = None):
        if message is None:
            message = "The requested operation type is not one this instrument performs."
        super().__init__(
            SDLInstrumentFeature.defined_execution_errors["OperationTypeNotSupported"],
            message=message,
        )


class DuplicateOperation(DefinedExecutionError):

    def __init__(self, message: Optional[str] = None):
        if message is None:
            message = "This operation identifier has already been accepted by this instrument."
        super().__init__(
            SDLInstrumentFeature.defined_execution_errors["DuplicateOperation"], message=message
        )


class ParameterOutOfRange(DefinedExecutionError):

    def __init__(self, message: Optional[str] = None):
        if message is None:
            message = "A parameter was missing, of the wrong type, or outside the range this instrument accepts."
        super().__init__(
            SDLInstrumentFeature.defined_execution_errors["ParameterOutOfRange"], message=message
        )


class InstrumentInMaintenance(DefinedExecutionError):

    def __init__(self, message: Optional[str] = None):
        if message is None:
            message = "The instrument is stopped for scheduled servicing and is not accepting work until the window closes."
        super().__init__(
            SDLInstrumentFeature.defined_execution_errors["InstrumentInMaintenance"],
            message=message,
        )


class InstrumentUnfit(DefinedExecutionError):

    def __init__(self, message: Optional[str] = None):
        if message is None:
            message = "The instrument has suffered a disabling fault and is not accepting work until it is serviced."
        super().__init__(
            SDLInstrumentFeature.defined_execution_errors["InstrumentUnfit"], message=message
        )
