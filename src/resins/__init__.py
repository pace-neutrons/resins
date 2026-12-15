"""Resins: Resolution functions for inelastic neutron scattering instruments."""

from importlib.metadata import version

from .instrument import Instrument as Instrument

__version__ = version("resins")
