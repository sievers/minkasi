import numpy as np

from minkasi.fitting import core, models


class DummyTOD:
    def __init__(self):
        self.info = {
            "dx": np.zeros((2, 3)),
            "dy": np.zeros((2, 3)),
        }

    def get_data_dims(self):
        return (2, 3)

    def get_empty(self, zero=False):
        if zero:
            return np.zeros((2, 3))
        return np.empty((2, 3))

    def get_data(self):
        return np.zeros((2, 3))

    def apply_noise(self, data):
        return np.array(data, copy=True)


def test_fitting_models_use_numpy_prod(monkeypatch):
    def deprecated_product(*args, **kwargs):
        raise AssertionError("np.product must not be used")

    monkeypatch.setattr(np, "product", deprecated_product, raising=False)
    sizes = []
    monkeypatch.setattr(models, "fill_gauss_src_c", lambda *args: sizes.append(args[-1]))
    monkeypatch.setattr(models, "fill_isobeta_c", lambda *args: sizes.append(args[-1]))
    monkeypatch.setattr(models, "fill_isobeta_derivs_c", lambda *args: sizes.append(args[-1]))

    tod = DummyTOD()
    gaussian = models.timestreams_from_gauss(0.0, 0.0, 1.0, tod)
    beta = models.timestreams_from_isobeta_c(np.zeros(5), tod)
    derivs, prediction = models.derivs_from_isobeta_c(np.array([0.0, 0.0, 1.0, 0.5, 2.0]), tod)

    assert sizes == [6, 6, 6]
    assert gaussian.shape == (2, 3)
    assert beta.shape == (2, 3)
    assert derivs.shape == (5, 2, 3)
    assert prediction.shape == (2, 3)


def test_fitting_core_derivative_flattening_uses_numpy_prod(monkeypatch):
    def deprecated_product(*args, **kwargs):
        raise AssertionError("np.product must not be used")

    monkeypatch.setattr(np, "product", deprecated_product, raising=False)

    class TODVector:
        tods = [DummyTOD()]

    def model(_params, _tod):
        return np.ones((2, 2, 3)), np.zeros((2, 3))

    chisq, gradient, curvature = core.get_timestream_chisq_curve_deriv_from_func(
        model,
        np.zeros(1),
        TODVector(),
    )

    assert chisq == 0
    assert gradient.shape == (2,)
    assert curvature.shape == (2, 2)
