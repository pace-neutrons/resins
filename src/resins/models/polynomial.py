"""
Collection of models based off polynomials.

All classes within are exposed for reference only and should not be instantiated directly. For
obtaining the :term:`resolution function` of an :term:`instrument`, please use the
`resins.instrument.Instrument.get_resolution_function` method.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numpy.polynomial.polynomial import Polynomial

from .mixins import GaussianKernel1DMixin, SimpleBroaden1DMixin
from .model_base import InstrumentModel, InvalidPointsError, ModelData

if TYPE_CHECKING:
    from jaxtyping import Float


@dataclass(init=True, repr=True, frozen=True, slots=True, kw_only=True)
class PolynomialModelData(ModelData):
    """
    Data for the `PolynomialModel1D` :term:`model`.

    Attributes
    ----------
    form
        The name of the :term:`model` form, i.e. the alias for `PolynomialModel1D`.
    citation
        The citation for the model. Please use this to look up more details and cite the model.
    restrictions
        All constraints that the model places on the :term:`settings<setting>`. If the value is a
        `list`, this signifies the `range` style (start, stop, step) tuple, and if it is a `set`, it
        is a set of explicitly allowed values.
    defaults
        The default values for the :term:`settings<setting>`, used when a value is not provided when
        creating the model.
    fit
        Polynomial coefficients.
    """

    fit: list[float]


class PolynomialModel1D(GaussianKernel1DMixin, SimpleBroaden1DMixin, InstrumentModel):
    """
    Model using a 1D polynomial to model an :term:`instrument`.

    Models the :term:`resolution` as a function of energy transfer (frequencies) only, with the
    output :term:`model` being a Gaussian. This is done by fitting a single power-series polynomial
    (see `numpy.polynomial.polynomial.Polynomial`) to the resolution curve, where the result of the
    polynomial is the width (sigma) of the Gaussian. The polynomial can be of any degree and is
    given via the `PolynomialModelData`.

    Parameters
    ----------
    model_data
        The data associated with the model for a given version of a given instrument.

    Attributes
    ----------
    input
        The names of the columns in the ``omega_q`` array expected by all computation methods, i.e.
        the names of the independent variables ([Q, w]) that the model models.
    data_class
        Reference to the `PolynomialModelData` type.
    polynomial : numpy.polynomial.polynomial.Polynomial
        The polynomial representing the resolution function.
    citation
    """

    input = ("energy_transfer",)

    data_class: ClassVar[type[PolynomialModelData]] = PolynomialModelData

    def __init__(self, model_data: PolynomialModelData):
        super().__init__(model_data)
        self.polynomial = Polynomial(model_data.fit)

    def get_characteristics(
        self, points: Float[np.ndarray, "energy_transfer dimension=1"]
    ) -> dict[str, Float[np.ndarray, " sigma"]]:
        """
        Computes the broadening width at each value of energy transfer (`points`).

        The model approximates the broadening using the Gaussian distribution, so the returned
        widths are in the form of the standard deviation (sigma).

        Parameters
        ----------
        points
            The energy transfer in meV at which to compute the width in sigma of the kernel.
            This *must* be a ``sample`` x 1 2D array where ``sample`` is the number of energy
            transfers.

        Returns
        -------
        characteristics
            The characteristics of the broadening function, i.e. the Gaussian width as sigma.

        Raises
        ------
        InvalidPointsError
            If `points` is not an appropriately shaped array.
        """
        try:
            points = points[:, 0]
        except IndexError as e:
            raise InvalidPointsError(
                f"The provided array of points (shape={points.shape}) is not valid. The points "
                f"array must be a Nx1 2D array where N is the number of energy transfers."
            ) from e
        return {"sigma": self.polynomial(points)}


@dataclass(init=True, repr=True, frozen=True, slots=True, kw_only=True)
class FlooredPolynomialModelData(ModelData):
    """
    Data for the `FlooredPolynomialModel1D` :term:`model`.

    Attributes
    ----------
    form
        The name of the :term:`model` form, i.e. the alias for `FlooredPolynomialModel1D`.
    citation
        The citation for the model. Please use this to look up more details and cite the model.
    restrictions
        All constraints that the model places on the :term:`settings<setting>`. If the value is a
        `list`, this signifies the `range` style (start, stop, step) tuple, and if it is a `set`, it
        is a set of explicitly allowed values.
    defaults
        The default values for the :term:`settings<setting>`, used when a value is not provided when
        creating the model.
    fit
        Polynomial coefficients, giving the width (sigma, in meV) as a function of energy transfer.
    minimum_sigma
        The smallest width (sigma, in meV) the model returns. Use ``0`` for no physical floor.
    """

    fit: list[float]
    minimum_sigma: float


class FlooredPolynomialModel1D(GaussianKernel1DMixin, SimpleBroaden1DMixin, InstrumentModel):
    """
    Model using a 1D polynomial with a minimum width to model an :term:`instrument`.

    Models the :term:`resolution` as a function of energy transfer (frequencies) only,
    with Gaussian shape. The width (sigma) is determined by a polynomial (see
    `numpy.polynomial.polynomial.Polynomial`) of the energy transfer, except where that
    value falls below `FlooredPolynomialModelData.minimum_sigma`. Unlike
    `DiscontinuousPolynomialModel1D` this is continuous, and the polynomial may be
    negative without error.

    Parameters
    ----------
    model_data
        The data associated with the model for a given version of a given instrument.

    Attributes
    ----------
    input
        The names of the columns in the ``omega_q`` array expected by all computation methods, i.e.
        the names of the independent variables ([Q, w]) that the model models.
    data_class
        Reference to the `FlooredPolynomialModelData` type.
    polynomial : numpy.polynomial.polynomial.Polynomial
        The polynomial representing the resolution function.
    minimum_sigma
        The smallest width (sigma, in meV) the model returns.
    citation
    """

    input = ("energy_transfer",)

    data_class: ClassVar[type[FlooredPolynomialModelData]] = FlooredPolynomialModelData

    def __init__(self, model_data: FlooredPolynomialModelData):
        super().__init__(model_data)
        self.polynomial = Polynomial(model_data.fit)
        self.minimum_sigma = model_data.minimum_sigma

    def get_characteristics(
        self, points: Float[np.ndarray, "energy_transfer dimension=1"]
    ) -> dict[str, Float[np.ndarray, " sigma"]]:
        """
        Computes the broadening width at each value of energy transfer (`points`).

        The model approximates the broadening using the Gaussian distribution, so the returned
        widths are in the form of the standard deviation (sigma).

        Parameters
        ----------
        points
            The energy transfer in meV at which to compute the width in sigma of the kernel.
            This *must* be a ``sample`` x 1 2D array where ``sample`` is the number of energy
            transfers.

        Returns
        -------
        characteristics
            The characteristics of the broadening function, i.e. the Gaussian width as sigma in meV.

        Raises
        ------
        InvalidPointsError
            If `points` is not an appropriately shaped array.
        """
        try:
            points = points[:, 0]
        except IndexError as err:
            raise InvalidPointsError(
                f"The provided array of points (shape={points.shape}) is not valid. The points "
                f"array must be a Nx1 2D array where N is the number of energy transfers."
            ) from err
        return {"sigma": np.maximum(self.polynomial(points), self.minimum_sigma)}


@dataclass(init=True, repr=True, frozen=True, slots=True, kw_only=True)
class DiscontinuousPolynomialModelData(ModelData):
    """
    Data for the `DiscontinuousPolynomialModel1D` :term:`model`.

    Attributes
    ----------
    form
        The name of the :term:`model` form, i.e. the alias for `DiscontinuousPolynomialModel1D`.
    citation
        The citation for the model. Please use this to look up more details and cite the model.
    restrictions
        All constraints that the model places on the :term:`settings<setting>`. If the value is a
        `list`, this signifies the `range` style (start, stop, step) tuple, and if it is a `set`, it
        is a set of explicitly allowed values.
    defaults
        The default values for the :term:`settings<setting>`, used when a value is not provided when
        creating the model.
    fit
        Polynomial coefficients.
    low_energy_cutoff
        The lower bound (in meV) for the energy transfer (frequencies), below which the ``sigma``
        values are set to the value of `low_energy_resolution`.
    low_energy_resolution
        The value (in meV) to which ``sigma`` is set when the energy transfer is lower than
        `low_energy_cutoff`.
    high_energy_cutoff
        The upper bound (in meV) for the energy transfer (frequencies), above which the ``sigma``
        values are set to the value of `high_energy_resolution`.
    high_energy_resolution
        The value (in meV) to which ``sigma`` is set when the energy transfer is higher than
        `high_energy_cutoff`.
    """

    fit: list[float]
    low_energy_cutoff: float = -np.inf
    low_energy_resolution: float = 0.0
    high_energy_cutoff: float = np.inf
    high_energy_resolution: float = 0.0


class DiscontinuousPolynomialModel1D(GaussianKernel1DMixin, SimpleBroaden1DMixin, InstrumentModel):
    """
    Model using a 1D polynomial to model an :term:`instrument`, but with values above and below
    certain energy transfer set to constant values.

    Models the :term:`resolution` as a function of energy transfer (frequencies) only, with the
    output :term:`model` being a Gaussian. This is done by fitting a single power-series polynomial
    (see `numpy.polynomial.polynomial.Polynomial`) to the resolution curve, where the result of the
    polynomial is the width (sigma) of the Gaussian. The polynomial can be of any degree and is
    given via the `PolynomialModelData`. However, all ``sigma`` values below
    `DiscontinuousPolynomialModelData.low_energy_cutoff` are set to the value of
    `DiscontinuousPolynomialModelData.low_energy_resolution` and similarly all ``sigma`` values
    above `DiscontinuousPolynomialModelData.high_energy_cutoff` are set to the value of
    `DiscontinuousPolynomialModelData.high_energy_resolution`.

    Parameters
    ----------
    model_data
        The data associated with the model for a given version of a given instrument.

    Attributes
    ----------
    input
        The names of the columns in the ``omega_q`` array expected by all computation methods, i.e.
        the names of the independent variables ([Q, w]) that the model models.
    data_class
        Reference to the `DiscontinuousPolynomialModelData` type.
    polynomial : numpy.polynomial.polynomial.Polynomial
        The polynomial representing the resolution function.
    low_energy_cutoff
        The lower bound (in meV) for the energy transfer (frequencies), below which the ``sigma``
        values are set to the value of `low_energy_resolution`.
    low_energy_resolution
        The value (in meV) to which ``sigma`` is set when the energy transfer is lower than
        `low_energy_cutoff`.
    high_energy_cutoff
        The upper bound (in meV) for the energy transfer (frequencies), above which the ``sigma``
        values are set to the value of `high_energy_resolution`.
    high_energy_resolution
        The value (in meV) to which ``sigma`` is set when the energy transfer is higher than
        `high_energy_cutoff`.
    citation
    """

    input = ("energy_transfer",)

    data_class: ClassVar[type[DiscontinuousPolynomialModelData]] = DiscontinuousPolynomialModelData

    def __init__(self, model_data: DiscontinuousPolynomialModelData):
        super().__init__(model_data)

        self.polynomial = Polynomial(model_data.fit)

        self.low_energy_cutoff = model_data.low_energy_cutoff
        self.low_energy_resolution = model_data.low_energy_resolution

        self.high_energy_cutoff = model_data.high_energy_cutoff
        self.high_energy_resolution = model_data.high_energy_resolution

    def get_characteristics(
        self, points: Float[np.ndarray, "energy_transfer dimension=1"]
    ) -> dict[str, Float[np.ndarray, " sigma"]]:
        """
        Computes the broadening width at each value of energy transfer given by `points`.

        The model approximates the broadening using the Gaussian distribution, so the returned
        widths are in the form of the standard deviation (sigma).

        Parameters
        ----------
        points
            The energy transfer in meV at which to compute the width in sigma of the kernel.
            This *must* be a ``sample`` x 1 2D array where ``sample`` is the number of energy
            transfers.

        Returns
        -------
        characteristics
            The characteristics of the broadening function, i.e. the Gaussian width as sigma in meV.

        Raises
        ------
        InvalidPointsError
            If `points` is not an appropriately shaped array.
        AssertionError
            If any computed width is not strictly positive.
        """
        try:
            points = points[:, 0]
        except IndexError as e:
            raise InvalidPointsError(
                f"The provided array of points (shape={points.shape}) is not valid. The points "
                f"array must be a Nx1 2D array where N is the number of energy transfers."
            ) from e

        result = self.polynomial(points)

        if np.any(result <= 0):
            raise AssertionError("polynomial broadening width is not strictly positive")

        result[points < self.low_energy_cutoff] = self.low_energy_resolution
        result[points > self.high_energy_cutoff] = self.high_energy_resolution

        return {"sigma": result}
