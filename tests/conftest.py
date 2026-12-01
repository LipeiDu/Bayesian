"""Generated data IO and smoothing fixtures for the backend suite."""

import numpy as np
import pytest

from bayesian import data_IO

LABEL = "5020__PbPb__hadron__pt_ch_cms____0-5"


@pytest.fixture
def synthetic_tables(tmp_path):
    tables = tmp_path / "tables"
    design = tables / "Design"
    prediction = tables / "Prediction"
    design.mkdir(parents=True)
    prediction.mkdir()
    ids = np.arange(230)
    for parameterization, selected in (("test1", ids), ("test2", np.delete(ids, [5, 25]))):
        header = "Design point indices: " + " ".join(map(str, selected))
        np.savetxt(design / f"Design__{parameterization}.dat", 6*selected[:, None] + np.arange(6), header=header)
    bin_min = np.arange(5., 17.)
    designs = np.linspace(0, 1, 32)
    means = (0.4 + 0.01*bin_min[:, None]) * (1 + 0.08*designs)
    errors = np.full_like(means, .01)
    means[5, 7] = 3.5
    errors[5, 7] = 1.0
    np.savetxt(prediction / f"Prediction__exponential__{LABEL}__values.dat", means)
    np.savetxt(prediction / f"Prediction__exponential__{LABEL}__errors.dat", errors)
    data_IO.write_dict_to_h5({
        "Data": {LABEL: {"xmin": bin_min, "xmax": bin_min+1, "y": means[:, 0], "y_err": errors[:, 0]}},
        "Prediction": {LABEL: {"y": means, "y_err": errors}},
    }, tmp_path, "observables.h5", verbose=False)
    return tmp_path
