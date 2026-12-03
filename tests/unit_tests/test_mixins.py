from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from resins.models.mixins import GaussianKernel1DMixin, SimpleBroaden1DMixin

DATA_DIR = Path(__file__).with_name("data")


class MockModelLinearWidth(GaussianKernel1DMixin):
    def get_characteristics(self, points):
        return {"sigma": np.arange(1, len(points) + 1)}


class MockModel(SimpleBroaden1DMixin):
    def __init__(self, idxs: list[int]):
        self.idxs = idxs

    def get_peak(self, points, *meshes):
        mesh = meshes[0]
        mesh_len = len(mesh)
        omega_len = len(points)

        new_mesh = np.zeros((omega_len, mesh_len))
        for i, idx in enumerate(self.idxs):
            new_mesh[i, np.arange(idx - 50, idx + 50, 1)] = 0.5

        return new_mesh


def _get_kernel_gaussian1d():
    omega_q = np.arange(0, 2000, 50)[:, np.newaxis]
    mesh = np.linspace(-100, 100, 1000)
    model = MockModelLinearWidth()

    return model.get_kernel(omega_q, mesh), mesh


def test_get_kernel():
    result, _ = _get_kernel_gaussian1d()
    assert_allclose(result, np.load(DATA_DIR / "_get_kernel_gaussian1d.npy"))


def _get_peak_gaussian1d():
    omega_q = np.arange(0, 2000, 50)[:, np.newaxis]
    mesh = np.linspace(-100, 2100, 10000)
    model = MockModelLinearWidth()

    return model.get_peak(omega_q, mesh), mesh


def test_get_peak_gaussian1d():
    result, _ = _get_peak_gaussian1d()
    assert_allclose(result, np.load(DATA_DIR / "_get_peak_gaussian1d.npy"))


def _broaden_simple():
    omega_q = np.arange(0, 2000, 50)[:, np.newaxis]
    mesh = np.arange(-100, 2100, 0.25)

    rs = np.random.RandomState(42)
    data = rs.random_sample(40)
    model = MockModel(np.arange(400, 8400, 200).tolist())

    return model.broaden(omega_q, data, mesh), mesh


def test_broaden_simple():
    result, _ = _broaden_simple()
    assert_allclose(result, np.load(DATA_DIR / "_broaden_simple.npy"))


def generate_data():
    # MPL is slow import, not needed for unit testing
    import matplotlib as mpl  # ruff: ignore[import-outside-top-level]  # ty: ignore[import-not-found]

    mpl.use("TkAgg")
    import matplotlib.pyplot as plt  # ruff: ignore[import-outside-top-level]  # ty: ignore[import-not-found]

    for func in [_get_kernel_gaussian1d, _get_peak_gaussian1d, _broaden_simple]:
        name = str(func.__name__)
        print(name)

        result, mesh = func()
        np.save(DATA_DIR / f"{name}.npy", result)

        fig, ax = plt.subplots()
        if len(np.shape(result)) == 1:
            ax.plot(mesh, result)
        else:
            for row in result:
                ax.plot(mesh, row)

        fig.savefig(DATA_DIR / f"{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    generate_data()
