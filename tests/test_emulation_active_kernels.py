from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.gaussian_process.kernels import Matern, RBF, Sum, WhiteKernel

from bayesian.emulation import base, sk_learn


def config(tmp_path, active):
    kernels = {
        'active': active,
        'matern': {'length_scale_bounds_factor': [.01, 100], 'nu': 1.5},
        'noise': {'args': {'noise_level': .25, 'noise_level_bounds': [.0001, 1]}},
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


@pytest.mark.parametrize('active', [['matern', 'noise'], ['rbf']])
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
        assert isinstance(gp.kernel.k2, WhiteKernel)
    assert cfg.settings['kernels']['active'] == active
    assert 'rbf' in cfg.settings['kernels']


@pytest.mark.parametrize('active', [[], ['matern', 'rbf'], ['matern', 'matern'], ['matern', 'typo']])
def test_invalid_active_kernel_selection_fails(tmp_path, active):
    with pytest.raises(ValueError):
        config(tmp_path, active).active_kernels
