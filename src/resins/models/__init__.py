"""
Package containing the implementation of the various :term:`models<model>`.

All classes within are exposed for reference only and should not be instantiated directly. For
obtaining the :term:`resolution function` of an :term:`instrument`, please use the
`resins.instrument.Instrument.get_resolution_function` method.

Advanced Use
------------
For work with custom models, see the `model_base` module, but do consider contributing any work.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .ideal import (
    GenericBoxcar1DModel,
    GenericGaussian1DModel,
    GenericLorentzian1DModel,
    GenericTrapezoid1DModel,
    GenericTriangle1DModel,
)
from .panther_abins import PantherAbINSModel
from .polynomial import (
    DiscontinuousPolynomialModel1D,
    FlooredPolynomialModel1D,
    PolynomialModel1D,
)
from .pychop import (
    PyChopModelCNCS,
    PyChopModelFermi,
    PyChopModelLET,
)
from .pychop import (
    PyChopModelNonFermi as PyChopModelNonFermi,
)
from .tosca_book import ToscaBookModel
from .vision_paper import VisionPaperModel

if TYPE_CHECKING:
    from .model_base import InstrumentModel


MODELS: dict[str, type[InstrumentModel]] = {
    "boxcar": GenericBoxcar1DModel,
    "triangle": GenericTriangle1DModel,
    "trapezoid": GenericTrapezoid1DModel,
    "gaussian": GenericGaussian1DModel,
    "lorentzian": GenericLorentzian1DModel,
    "polynomial_1d": PolynomialModel1D,
    "discontinuous_polynomial": DiscontinuousPolynomialModel1D,
    "floored_polynomial": FlooredPolynomialModel1D,
    "tosca_book": ToscaBookModel,
    "vision_paper": VisionPaperModel,
    "panther_abins_polynomial": PantherAbINSModel,
    "pychop_fit_fermi": PyChopModelFermi,
    "pychop_fit_cncs": PyChopModelCNCS,
    "pychop_fit_let": PyChopModelLET,
}
"""A dictionary mapping the unique name of a model to the corresponding class."""
