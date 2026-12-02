"""SiLA 2 interface of the emulated instruments."""

from __future__ import annotations
import json
from datetime import timedelta
from typing import TYPE_CHECKING
from sila2.server import MetadataDict
from sila2.server import ObservableCommandInstance
from laboratories.common.sila.sdl_sila.generated.sdlinstrument import QueryOperation_Responses
from laboratories.common.sila.sdl_sila.generated.sdlinstrument import RunOperation_Responses
from laboratories.common.sila.sdl_sila.generated.sdlinstrument import SDLInstrumentBase
from laboratories.common.sila.sdl_sila.generated.sdlinstrument.sdlinstrument_errors import (
    DuplicateOperation,
)
from laboratories.common.sila.sdl_sila.generated.sdlinstrument.sdlinstrument_errors import (
    InstrumentBusy,
)
from laboratories.common.sila.sdl_sila.generated.sdlinstrument.sdlinstrument_errors import (
    InstrumentInMaintenance,
)
from laboratories.common.sila.sdl_sila.generated.sdlinstrument.sdlinstrument_errors import (
    InstrumentUnfit,
)
from laboratories.common.sila.sdl_sila.generated.sdlinstrument.sdlinstrument_errors import (
    OperationTypeNotSupported,
)
from laboratories.common.sila.sdl_sila.generated.sdlinstrument.sdlinstrument_errors import (
    ParameterOutOfRange,
)

if TYPE_CHECKING:
    from laboratories.common.sila.sdl_sila.server import Server


class SDLInstrumentImpl(SDLInstrumentBase):

    def __init__(self, parent_server: Server) -> None:
        super().__init__(parent_server=parent_server)
        self.device = parent_server.device
        self.RunOperation_default_lifetime_of_execution = timedelta(
            seconds=max(600.0, self.device.max_operation_seconds() * 4.0)
        )
        self.update_State(self.device.state_label())
        self.update_CurrentOperationId("")

    def get_InstrumentName(self, *, metadata: MetadataDict) -> str:
        return self.device.name

    def get_InstrumentClass(self, *, metadata: MetadataDict) -> str:
        return self.device.instrument_class

    def get_SupportedOperationTypes(self, *, metadata: MetadataDict) -> str:
        return json.dumps(sorted(self.device.supported_operation_types))

    def get_SupportedParameters(self, *, metadata: MetadataDict) -> str:
        return json.dumps(self.device.supported_parameters())

    def QueryOperation(
        self, OperationId: str, *, metadata: MetadataDict
    ) -> QueryOperation_Responses:
        rec = self.device.operation_record(OperationId)
        if rec is None:
            return QueryOperation_Responses(
                Known=False,
                Finished=False,
                Succeeded=False,
                SampleConsumed=False,
                InstrumentFit=self.device.is_fit(),
                ActualStartMinute=0.0,
                ActualEndMinute=0.0,
                ResultPayload="{}",
            )
        return QueryOperation_Responses(
            Known=True,
            Finished=bool(rec.get("finished")),
            Succeeded=bool(rec.get("succeeded")),
            SampleConsumed=bool(rec.get("sample_consumed")),
            InstrumentFit=self.device.is_fit(),
            ActualStartMinute=float(rec.get("start_minute") or 0.0),
            ActualEndMinute=float(rec.get("end_minute") or 0.0),
            ResultPayload=json.dumps(rec.get("payload") or {}),
        )

    def RunOperation(
        self,
        OperationId: str,
        OperationType: str,
        ExperimentId: str,
        Parameters: str,
        *,
        metadata: MetadataDict,
        instance: ObservableCommandInstance,
    ) -> RunOperation_Responses:
        if not self.device.is_fit():
            raise InstrumentUnfit(
                "%s has a disabling fault and is not accepting work" % self.device.name
            )
        try:
            _dur = self.device.nominal_minutes(OperationType, {})
        except Exception:
            _dur = 0.0
        window = self.device.maintenance_conflict(_dur)
        if window is not None:
            raise InstrumentInMaintenance(
                "%s is stopped for servicing over [%g, %g] min and cannot complete this operation before it"
                % (self.device.name, window[0], window[1])
            )
        if OperationType not in self.device.supported_operation_types:
            raise OperationTypeNotSupported(
                "%s performs %s, not %s"
                % (
                    self.device.name,
                    "/".join(sorted(self.device.supported_operation_types)),
                    OperationType,
                )
            )
        if self.device.has_run(OperationId):
            raise DuplicateOperation(
                "%s has already accepted operation %s" % (self.device.name, OperationId)
            )
        try:
            params = json.loads(Parameters) if Parameters else {}
        except ValueError:
            raise ParameterOutOfRange("%s: parameters were not valid JSON" % self.device.name)
        bad = self.device.check_parameters(params)
        if bad:
            raise ParameterOutOfRange("%s: %s" % (self.device.name, bad))
        if not self.device.acquire(OperationId):
            raise InstrumentBusy(
                "%s is executing %s and cannot accept %s"
                % (self.device.name, self.device.current_operation_id(), OperationId)
            )
        self.update_State("Busy")
        self.update_CurrentOperationId(OperationId)
        instance.begin_execution()
        outcome = self.device.execute(
            operation_id=OperationId,
            operation_type=OperationType,
            experiment_id=ExperimentId,
            params=params,
            progress=instance,
        )
        self.device.release(OperationId, ok=outcome.succeeded)
        self.update_CurrentOperationId("")
        self.update_State(self.device.state_label())
        return RunOperation_Responses(
            ActualStartMinute=float(outcome.start_minute),
            ActualEndMinute=float(outcome.end_minute),
            Succeeded=bool(outcome.succeeded),
            SampleConsumed=bool(outcome.sample_consumed),
            InstrumentFit=bool(outcome.instrument_fit),
            ResultPayload=json.dumps(outcome.payload),
        )
