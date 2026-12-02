"""SiLA 2 interface of the emulated instruments."""

from os.path import dirname
from os.path import join
from sila2.framework import Feature

SDLInstrumentFeature = Feature(join(dirname(__file__), "SDLInstrument.sila.xml"))
