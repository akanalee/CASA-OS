"""SiLA 2 interface of the emulated instruments."""

from __future__ import annotations
from typing import Set
from sila2.client import SilaClient
from sila2.framework import FullyQualifiedFeatureIdentifier
from laboratories.common.sila.sdl_sila.generated import sdlinstrument


class Client(SilaClient):
    SDLInstrument: sdlinstrument.SDLInstrumentClient
    _expected_features: Set[FullyQualifiedFeatureIdentifier] = {
        FullyQualifiedFeatureIdentifier("org.silastandard/core/SiLAService/v1"),
        FullyQualifiedFeatureIdentifier("io.casaos/instruments/SDLInstrument/v1"),
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._register_defined_execution_error_class(
            sdlinstrument.SDLInstrumentFeature.defined_execution_errors["InstrumentBusy"],
            sdlinstrument.InstrumentBusy,
        )
        self._register_defined_execution_error_class(
            sdlinstrument.SDLInstrumentFeature.defined_execution_errors[
                "OperationTypeNotSupported"
            ],
            sdlinstrument.OperationTypeNotSupported,
        )
        self._register_defined_execution_error_class(
            sdlinstrument.SDLInstrumentFeature.defined_execution_errors["DuplicateOperation"],
            sdlinstrument.DuplicateOperation,
        )
        self._register_defined_execution_error_class(
            sdlinstrument.SDLInstrumentFeature.defined_execution_errors["ParameterOutOfRange"],
            sdlinstrument.ParameterOutOfRange,
        )
        self._register_defined_execution_error_class(
            sdlinstrument.SDLInstrumentFeature.defined_execution_errors["InstrumentInMaintenance"],
            sdlinstrument.InstrumentInMaintenance,
        )
        self._register_defined_execution_error_class(
            sdlinstrument.SDLInstrumentFeature.defined_execution_errors["InstrumentUnfit"],
            sdlinstrument.InstrumentUnfit,
        )
