"""SiLA 2 interface of the emulated instruments."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Iterable
    from typing import Optional
    from laboratories.common.sila.sdl_sila.generated.sdlinstrument.sdlinstrument_types import (
        QueryOperation_Responses,
    )
    from laboratories.common.sila.sdl_sila.generated.sdlinstrument.sdlinstrument_types import (
        RunOperation_Responses,
    )
    from sila2.client import ClientMetadataInstance
    from sila2.client import ClientObservableCommandInstance
    from sila2.client import ClientObservableProperty
    from sila2.client import ClientUnobservableProperty


class SDLInstrumentClient:
    InstrumentName: ClientUnobservableProperty[str]
    InstrumentClass: ClientUnobservableProperty[str]
    SupportedOperationTypes: ClientUnobservableProperty[str]
    SupportedParameters: ClientUnobservableProperty[str]
    State: ClientObservableProperty[str]
    CurrentOperationId: ClientObservableProperty[str]

    def QueryOperation(
        self, OperationId: str, *, metadata: Optional[Iterable[ClientMetadataInstance]] = None
    ) -> QueryOperation_Responses: ...

    def RunOperation(
        self,
        OperationId: str,
        OperationType: str,
        ExperimentId: str,
        Parameters: str,
        *,
        metadata: Optional[Iterable[ClientMetadataInstance]] = None,
    ) -> ClientObservableCommandInstance[RunOperation_Responses]: ...
