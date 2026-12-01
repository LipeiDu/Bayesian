from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, Sum, WhiteKernel

from bayesian.emulation import base, sk_learn


def config(tmp_path, active):
    kernels = {
        'active': active,
        'matern': {'length_scale_bounds_factor': [.01, 100], 'nu': 1.5},
        'noise': {'args': {'noise_level': .25, 'noise_level_bounds': [.0001, 1]}},
        'constant': {'constant_value': .25, 'constant_value_bounds': [.001, 1]},
        # Inactive RBF is deliberately last: it previously replaced Matérn + noise.
        'rbf': {'length_scale_bounds_factor': [.01, 100]},
    }
    parent = SimpleNamespace(
        emulation_outputfile=tmp_path/'unused.pkl', observables_filename='unused.h5',
        analysis_config={'parameterization': {'test': {'min': [0., 0.], 'max': [1., 1.]}}},
        parameterization='test',
    )
    return base.ConcreteEmulatorConfig('sk_learn', parent, {
        'kernels': kernels, 'n_pc': None, 'GPR': {'alpha': 1e-10, 'n_restarts': 0},
    }, observable_slices=[slice(0, 1)])


@pytest.mark.parametrize('active', [
    ['matern', 'noise'], ['noise', 'matern'], ['constant', 'matern'], ['rbf']
])
@pytest.mark.filterwarnings('ignore::sklearn.exceptions.ConvergenceWarning')
def test_fitted_kernel_obeys_active_list(tmp_path, monkeypatch, active):
    cfg = config(tmp_path, active)
    monkeypatch.setattr(base.data_IO, 'predictions_matrix_from_h5', lambda *a, **k: np.array([[.2], [.4], [.3]]))
    monkeypatch.setattr(base.data_IO, 'design_array_from_h5', lambda *a, **k: np.array([[0., .2], [.5, .4], [1., .8]]))
    gp = sk_learn.fit_emulator_group(cfg)['emulators'][0]
    if active == ['rbf']:
        assert isinstance(gp.kernel, RBF)
    else:
        assert isinstance(gp.kernel, Sum)
        assert isinstance(gp.kernel.k1, Matern)
        assert isinstance(gp.kernel.k2, WhiteKernel if 'noise' in active else ConstantKernel)
    assert cfg.settings['kernels']['active'] == active
    assert 'rbf' in cfg.settings['kernels']


@pytest.mark.parametrize('active', [[], ['matern', 'rbf'], ['matern', 'matern'], ['matern', 'typo']])
def test_invalid_active_kernel_selection_fails(tmp_path, active):
    with pytest.raises(ValueError):
        config(tmp_path, active).active_kernels


@pytest.mark.parametrize("setting", ["use_mc_variance", "predict_latent"])
def test_shared_cached_gp_rejects_independent_bin_options(tmp_path, setting):
    cfg = config(tmp_path, ['matern', 'noise'])
    base.write_emulators(cfg, {"emulators": []})
    cfg.settings["GPR"][setting] = True
    with pytest.raises(ValueError, match="require independent-bin GPs"):
        base.read_emulators(cfg)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_shared_gp_uses_successive_observable_seeds(tmp_path, monkeypatch):
    cfg = config(tmp_path, ["rbf", "constant", "noise"])
    cfg.settings["GPR"]["random_seed"] = 314159
    cfg.observable_slices = [slice(0, 2), slice(2, 3)]
    design = np.array([[0., .2], [.5, .4], [1., .8]])
    predictions = np.array([[.2, .7, .2], [.4, .8, .4], [.3, .45, .3]])
    monkeypatch.setattr(base.data_IO, "predictions_matrix_from_h5", lambda *a, **k: predictions)
    monkeypatch.setattr(base.data_IO, "design_array_from_h5", lambda *a, **k: design)
    models = sk_learn.fit_emulator_group(cfg)["emulators"]
    assert [model.random_state for model in models] == [314159, 314160]
    np.testing.assert_array_equal(models[0].y_train_, predictions[:, :2])


@pytest.mark.filterwarnings('ignore::sklearn.exceptions.ConvergenceWarning')
def test_independent_bins_use_native_errors_and_predict_latent(tmp_path, monkeypatch):
    cfg = config(tmp_path, ['noise', 'matern', 'constant'])
    cfg.observable_slices = [slice(0, 2)]
    cfg.settings["GPR"].update(independent_bins=True, use_mc_variance=True, predict_latent=True, random_seed=71)
    design = np.array([[0., .2], [.5, .4], [1., .8]])
    predictions = np.array([[.2, .7], [.4, .8], [.3, .45]])
    errors = np.array([[.01, .02], [.03, .07], [.04, .08]])
    monkeypatch.setattr(base.data_IO, 'predictions_matrix_from_h5',
                        lambda *a, field='y', **k: {'y': predictions, 'y_err': errors}[field])
    monkeypatch.setattr(base.data_IO, 'design_array_from_h5', lambda *a, **k: design)
    result = sk_learn.fit_emulator_group(cfg)
    gp_bins, = result["emulators"]
    means, sd = gp_bins.predict(design, return_std=True)
    for i, gp in enumerate(gp_bins.models):
        np.testing.assert_array_equal(gp.alpha, cfg.alpha + errors[:, i]**2)
        np.testing.assert_array_equal(gp.y_train_, predictions[:, i])
        assert gp.random_state == 71
        gp_mean, gp_sd = gp.predict(design, return_std=True)
        np.testing.assert_allclose(means[:, i], gp_mean)
        np.testing.assert_allclose(sd[:, i]**2, gp_sd**2 - gp.kernel_.k1.k2.noise_level)

    base.write_emulators(cfg, result)
    reloaded = base.read_emulators(cfg)
    np.testing.assert_array_equal(reloaded["emulators"][0].predict(design), means)
    cfg.settings["GPR"]["predict_latent"] = False
    with pytest.raises(ValueError, match="recipe does not match"):
        sk_learn.fit_emulator_group(cfg)
    cfg.settings["GPR"].update(independent_bins=False, use_mc_variance=False)
    with pytest.raises(ValueError, match="recipe does not match"):
        sk_learn.fit_emulator_group(cfg)
