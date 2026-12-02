"""SiLA 2 interface of the emulated instruments."""

from __future__ import annotations
from abc import ABC
from abc import abstractmethod
from datetime import timedelta
from queue import Queue
from typing import TYPE_CHECKING
from typing import Optional
from typing import Union
from sila2.server import FeatureImplementationBase
from sila2.server import MetadataDict
from sila2.server import ObservableCommandInstance
from laboratories.common.sila.sdl_sila.generated.sdlinstrument.sdlinstrument_types import (
    QueryOperation_Responses,
)
from laboratories.common.sila.sdl_sila.generated.sdlinstrument.sdlinstrument_types import (
    RunOperation_Responses,
)

if TYPE_CHECKING:
    from laboratories.common.sila.sdl_sila.server import Server


class SDLInstrumentBase(FeatureImplementationBase, ABC):
    parent_server: Server
    _State_producer_queue: Queue[Union[str, Exception]]
    _State_current_value: str
    _CurrentOperationId_producer_queue: Queue[Union[str, Exception]]
    _CurrentOperationId_current_value: str
    RunOperation_default_lifetime_of_execution: Optional[timedelta]

    def __init__(self, parent_server: Server):
        super().__init__(parent_server=parent_server)
        self._State_producer_queue = Queue()
        self._CurrentOperationId_producer_queue = Queue()
        self.RunOperation_default_lifetime_of_execution = None

    @abstractmethod
    def get_InstrumentName(self, *, metadata: MetadataDict) -> str:
        pass

    @abstractmethod
    def get_InstrumentClass(self, *, metadata: MetadataDict) -> str:
        pass

    @abstractmethod
    def get_SupportedOperationTypes(self, *, metadata: MetadataDict) -> str:
        pass

    @abstractmethod
    def get_SupportedParameters(self, *, metadata: MetadataDict) -> str:
        pass

    def update_State(self, State: str, queue: Optional[Queue[str]] = None) -> None:
        if queue is None:
            queue = self._State_producer_queue
            self._State_current_value = State
        queue.put(State)

    def State_on_subscription(self, *, metadata: MetadataDict) -> Optional[Queue[str]]:
        pass

    def abort_State_subscriptions(
        self, error: Exception, queue: Optional[Queue[str]] = None
    ) -> None:
        if queue is None:
            queue = self._State_producer_queue
        queue.put(error)

    @property
    def current_State(self) -> str:
        try:
            return self._State_current_value
        except AttributeError:
            raise AttributeError("Observable property State has never been set")

    def update_CurrentOperationId(
        self, CurrentOperationId: str, queue: Optional[Queue[str]] = None
    ) -> None:
        if queue is None:
            queue = self._CurrentOperationId_producer_queue
            self._CurrentOperationId_current_value = CurrentOperationId
        queue.put(CurrentOperationId)

    def CurrentOperationId_on_subscription(self, *, metadata: MetadataDict) -> Optional[Queue[str]]:
        pass

    def abort_CurrentOperationId_subscriptions(
        self, error: Exception, queue: Optional[Queue[str]] = None
    ) -> None:
        if queue is None:
            queue = self._CurrentOperationId_producer_queue
        queue.put(error)

    @property
    def current_CurrentOperationId(self) -> str:
        try:
            return self._CurrentOperationId_current_value
        except AttributeError:
            raise AttributeError("Observable property CurrentOperationId has never been set")

    @abstractmethod
    def QueryOperation(
        self, OperationId: str, *, metadata: MetadataDict
    ) -> QueryOperation_Responses:
        pass

    @abstractmethod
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
        pass
