from __future__ import absolute_import, division, print_function

import os
import pickle
import sys

import numpy as np
import torch
import torch.nn as nn


DEFAULT_DTYPE = torch.float32


class MaxMixturePrior(nn.Module):
    def __init__(
        self,
        prior_folder="prior",
        num_gaussians=6,
        dtype=DEFAULT_DTYPE,
        epsilon=1e-16,
        use_merged=True,
        **kwargs,
    ):
        super().__init__()

        if dtype == DEFAULT_DTYPE:
            np_dtype = np.float32
        elif dtype == torch.float64:
            np_dtype = np.float64
        else:
            print(f"Unknown float type {dtype}, exiting!")
            sys.exit(-1)

        self.num_gaussians = num_gaussians
        self.epsilon = epsilon
        self.use_merged = use_merged
        gmm_fn = f"gmm_{num_gaussians:02d}.pkl"

        full_gmm_fn = os.path.join(prior_folder, gmm_fn)
        if not os.path.exists(full_gmm_fn):
            print(f'The path to the mixture prior "{full_gmm_fn}" does not exist, exiting!')
            sys.exit(-1)

        with open(full_gmm_fn, "rb") as handle:
            gmm = pickle.load(handle, encoding="latin1")

        if isinstance(gmm, dict):
            means = gmm["means"].astype(np_dtype)
            covs = gmm["covars"].astype(np_dtype)
            weights = gmm["weights"].astype(np_dtype)
        elif "sklearn.mixture.gmm.GMM" in str(type(gmm)):
            means = gmm.means_.astype(np_dtype)
            covs = gmm.covars_.astype(np_dtype)
            weights = gmm.weights_.astype(np_dtype)
        else:
            print(f"Unknown type for the prior: {type(gmm)}, exiting!")
            sys.exit(-1)

        self.register_buffer("means", torch.tensor(means, dtype=dtype))
        self.register_buffer("covs", torch.tensor(covs, dtype=dtype))

        precisions = np.stack([np.linalg.inv(cov) for cov in covs]).astype(np_dtype)
        self.register_buffer("precisions", torch.tensor(precisions, dtype=dtype))

        sqrdets = np.array([np.sqrt(np.linalg.det(c)) for c in gmm["covars"]])
        const = (2 * np.pi) ** (69 / 2.0)
        nll_weights = np.asarray(gmm["weights"] / (const * (sqrdets / sqrdets.min())))
        self.register_buffer(
            "nll_weights",
            torch.tensor(nll_weights, dtype=dtype).unsqueeze(dim=0),
        )
        self.register_buffer(
            "weights",
            torch.tensor(weights, dtype=dtype).unsqueeze(dim=0),
        )
        self.register_buffer("pi_term", torch.log(torch.tensor(2 * np.pi, dtype=dtype)))
        cov_dets = [np.log(np.linalg.det(cov.astype(np_dtype)) + epsilon) for cov in covs]
        self.register_buffer("cov_dets", torch.tensor(cov_dets, dtype=dtype))
        self.random_var_dim = self.means.shape[1]

    def merged_log_likelihood(self, pose, betas):
        del betas
        diff_from_mean = pose.unsqueeze(dim=1) - self.means
        prec_diff_prod = torch.einsum("mij,bmj->bmi", [self.precisions, diff_from_mean])
        diff_prec_quadratic = (prec_diff_prod * diff_from_mean).sum(dim=-1)
        curr_loglikelihood = 0.5 * diff_prec_quadratic - torch.log(self.nll_weights)
        min_likelihood, _ = torch.min(curr_loglikelihood, dim=1)
        return min_likelihood

    def forward(self, pose, betas):
        return self.merged_log_likelihood(pose, betas)

