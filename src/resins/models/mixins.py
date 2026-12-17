"""
Mixins providing generic implementations for `~resins.models.model_base.InstrumentModel` methods.

The classes defined here are mixins to be used by specific models via multiple inheritance, allowing
common code to be shared between models. Please note, however, that when doing this, the mixin
**must** be the first base class (i.e. ``class Foo(Mixin, InstrumentModel)``) so that its
implementation of a method overrides the abstract declaration in ``InstrumentModel``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np
from scipy.stats import norm

if TYPE_CHECKING:
    from jaxtyping import Float

    class _HasCharacteristics(Protocol):
        def get_characteristics(
            self, points: Float[np.ndarray, "sample dimension=1"]
        ) -> dict[str, Float[np.ndarray, " sample"]]: ...

    class _HasGetPeak(Protocol):
        def get_peak(
            self,
            points: Float[np.ndarray, "sample dimension=1"],
            *meshes: Float[np.ndarray, " mesh"],
        ) -> Float[np.ndarray, "sample mesh"]: ...


def unpack_1d_mesh(meshes: tuple[Float[np.ndarray, " mesh"], ...]) -> Float[np.ndarray, " mesh"]:
    """
    Validate and extract the single 1D mesh from ``*meshes``.

    Parameters
    ----------
    meshes
        Tuple of mesh arrays passed via ``*meshes``.

    Returns
    -------
    mesh
        The single 1D mesh array.

    Raises
    ------
    ValueError
        If ``meshes`` does not contain exactly one 1D array.
    """
    if len(meshes) != 1:
        raise ValueError(f"Expected 1 mesh for 1D model, got {len(meshes)}.")
    mesh = meshes[0]
    if mesh.ndim != 1:
        raise ValueError(f"`mesh` must be a 1D array, got {mesh.ndim} dimensions.")
    return mesh


class GaussianKernel1DMixin:
    """
    A mixin providing the implementation for the Gaussian kernel ``get_kernel`` method.

    Implements `resins.models.model_base.InstrumentModel.get_kernel` method of models
    whose broadening can be represented by a 1D Gaussian distribution. Any model that satisfies this
    condition should inherit the ``get_kernel`` method from this mixin instead of writing its own
    implementation.

    Technically, any model that implements the
    `resins.models.model_base.InstrumentModel.get_characteristics` method and which
    returns the ``sigma`` parameter in its dictionary can use this mixin to inherit the Gaussian
    ``get_kernel`` method. However, it is recommended that only models that actually model a
    Gaussian kernel should use this mixin.
    """

    def get_kernel(
        self: _HasCharacteristics,
        points: Float[np.ndarray, "sample dimension=1"],
        *meshes: Float[np.ndarray, " mesh"],
    ) -> Float[np.ndarray, "sample mesh"]:
        """
        Compute the Gaussian kernel centered on zero on a 1D mesh at each point in `points`.

        Parameters
        ----------
        points
            The energy transfer or momentum scalar for which to compute the kernel. This *must* be
            a Nx1 2D array where N is the number of w/Q values.
        *meshes
            A single 1D mesh array on which to evaluate the kernel. Must encompass 0.

        Returns
        -------
        kernels
            The Gaussian kernel at w/Q point as given by this model, computed on the
            mesh and centered on zero. This is a 2D N x M array where N is the number of w/Q
            values and M is the length of the mesh array.
        """
        mesh = unpack_1d_mesh(meshes)
        # Call via the class; `self` is annotated as a Protocol with no `_get_kernel` method.
        return GaussianKernel1DMixin._get_kernel(self, points, mesh, 0.0)

    def get_peak(
        self: _HasCharacteristics,
        points: Float[np.ndarray, "sample dimension=1"],
        *meshes: Float[np.ndarray, " mesh"],
    ) -> Float[np.ndarray, "sample mesh"]:
        r"""
        Compute the Gaussian broadening peak on a 1D mesh at each point in `points`.

        Parameters
        ----------
        points
            The energy transfer or momentum scalar for which to compute the peak. This *must* be a
            Nx1 2D array where N is the number of w/Q values.
        *meshes
            A single 1D mesh array on which to evaluate the kernel. *Must* span the
            `points` w\Q space of interest.

        Returns
        -------
        peaks
            The Gaussian peak at each w/Q point in `points` as given by this model, computed on the
            mesh and centered on the corresponding w/Q. This is a 2D N x M array where
            N is the number of w/Q values and M is the length of the mesh array.
        """
        mesh = unpack_1d_mesh(meshes)
        # Call via the class; `self` is annotated as a Protocol with no `_get_kernel` method.
        return GaussianKernel1DMixin._get_kernel(self, points, mesh, points)

    def _get_kernel(
        self: _HasCharacteristics,
        points: Float[np.ndarray, "sample dimension=1"],
        mesh: Float[np.ndarray, " mesh"],
        displacement: float | Float[np.ndarray, " sample"] = 0.0,
    ) -> Float[np.ndarray, "sample mesh"]:
        """
        Compute the kernel using the specified `displacement`.

        Parameters
        ----------
        points
            The energy transfer points at which to compute the kernel, as a ``sample`` x 1 2D
            array where ``sample`` is the number of points. Passed to `get_characteristics` for
            the width.
        mesh
            The energy transfer mesh on which to evaluate the kernel.
        displacement
            The displacement of the kernel center, either a single value applied to every point
            or a 1D array with one value per energy transfer.

        Returns
        -------
        kernel
            The Gaussian kernel evaluated on `mesh` for each point of `points`, as a ``sample`` x
            ``len(mesh)`` array.
        """
        new_mesh = np.zeros((len(points), len(mesh)))
        new_mesh[:, :] = mesh

        sigma = self.get_characteristics(points)["sigma"]
        return norm.pdf(new_mesh, loc=displacement, scale=sigma[:, np.newaxis])


class SimpleBroaden1DMixin:
    """
    A mixin providing the most simple implementation for the ``broaden`` method.

    Implements `resins.models.model_base.InstrumentModel.convolve` method in the
    most simple and basic way - the dot product between the matrix of kernels (obtained from the
    ``get_kernel`` method) and the intensities.

    This implementation should be mostly used as a reference method given that it is correct but
    inefficient. It should be able to work with any model, so it may be used when other
    implementations are unavailable.
    """

    def broaden(
        self: _HasGetPeak,
        points: Float[np.ndarray, "sample dimension=1"],
        data: Float[np.ndarray, " data"],
        *meshes: Float[np.ndarray, " mesh"],
    ) -> Float[np.ndarray, " spectrum"]:
        """
        Broadens the `data` on a 1D mesh using the straightforward scheme.

        Parameters
        ----------
        points
            The independent variable (energy transfer or momentum scalar) whose `data` to broaden.
            This *must* be a ``sample`` x 1 2D array where ``sample`` is the number of w/Q values
            for which there is `data`. Therefore, the ``sample`` dimension *must* match the length
            of the `data` array.
        data
            The intensities at the w/Q `points`.
        *meshes
            A single 1D mesh array to use for the broadening. *Must* span the entire
            `points` space of interest.

        Returns
        -------
        spectrum
            The broadened spectrum. This is a 1D array of the same length as the mesh.
        """
        mesh = unpack_1d_mesh(meshes)
        kernels = self.get_peak(points, mesh)
        return np.einsum("i,ij...->j...", data, kernels)
