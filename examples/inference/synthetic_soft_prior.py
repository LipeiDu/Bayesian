"""Generate small soft-prior fixtures without using study data."""

import pickle

import numpy as np
from scipy.stats import gaussian_kde


def write_soft_prior(directory, model_type):
    payload = {
        "model_type": model_type,
        "columns": ["nucleon_width", "normalization"],
        "prior_ranges": [[0.5, 1.5], [10.0, 20.0]],
        "transform": "logit_box",
        "source_project": "synthetic documentation example",
    }
    rng = np.random.default_rng(58213)
    if model_type == "gaussian_kde":
        latent = rng.multivariate_normal([0.12, -0.1], [[0.31, 0.12], [0.12, 0.26]], size=192)
        payload["kde"] = gaussian_kde(latent.T)
        path = directory / "synthetic-soft-kde.pkl"
        with path.open("xb") as f:
            pickle.dump(payload, f)
        return path
    if model_type == "torch_realnvp_2d":
        import torch

        architecture = {"n_coupling_layers": 2, "hidden_features": 4, "hidden_layers": 1, "scale_limit": 0.5}
        state = {}
        for i, mask in enumerate(([1.0, 0.0], [0.0, 1.0])):
            prefix = f"layers.{i}."
            state[prefix + "mask"] = torch.tensor(mask, dtype=torch.float32)
            for layer, shape in (("0.weight", (4, 2)), ("0.bias", (4,)),
                                 ("2.weight", (4, 4)), ("2.bias", (4,))):
                state[prefix + "nn.net." + layer] = torch.tensor(
                    rng.normal(0, 0.15, size=shape), dtype=torch.float32,
                )
        payload.update(architecture=architecture, state_dict=state, standardize=True,
                       z_mean=[0.08, -0.12], z_std=[0.62, 0.55])
        path = directory / "synthetic-soft-flow.pt"
        torch.save(payload, path)
        return path
    raise ValueError(f"Unsupported synthetic soft-prior type {model_type!r}")
