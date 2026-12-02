"""SiLA 2 interface of the emulated instruments."""

from typing import Optional
from uuid import UUID
from uuid import uuid4
from sila2.server import SilaServer
from laboratories.common.sila.sdl_sila.feature_implementations.sdlinstrument_impl import (
    SDLInstrumentImpl,
)
from laboratories.common.sila.sdl_sila.generated.sdlinstrument import SDLInstrumentFeature


class Server(SilaServer):

    def __init__(
        self,
        device,
        server_uuid: Optional[UUID] = None,
        name: Optional[str] = None,
        description: Optional[str] = None,
    ):
        self.device = device
        if name is None:
            name = device.name
        if description is None:
            description = "%s (%s) of a self-driving laboratory" % (
                device.name,
                device.instrument_class,
            )
        super().__init__(
            server_name=name[:255],
            server_description=description,
            server_type="SDLInstrument",
            server_version="0.1",
            server_vendor_url="https://github.com",
            server_uuid=server_uuid if server_uuid is not None else uuid4(),
        )
        self.sdlinstrument = SDLInstrumentImpl(self)
        self.set_feature_implementation(SDLInstrumentFeature, self.sdlinstrument)
