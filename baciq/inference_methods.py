from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from typing import Tuple


def get_proteins_and_indices(data: pd.DataFrame) -> Tuple[pd.Series, np.array]:
    if 'Protein ID' not in data:
        raise KeyError('Expected "Protein ID" in input data')

    codes, proteins = pd.factorize(data['Protein ID'])
    return proteins, codes.astype(int)


class Base_Modeler(ABC):
    def __init__(self,
                 samples: int,
                 chains: int,
                 tuning: int,
                 channel: str):
        super().__init__()
        self.samples = samples
        self.chains = chains
        self.tuning = tuning
        self.channel = channel

    @abstractmethod
    def fit_quantiles(self,
                      data: pd.DataFrame,
                      quantiles: np.array) -> pd.DataFrame:
        pass

    @abstractmethod
    def fit_histogram(self,
                      data: pd.DataFrame,
                      bin_width: float) -> pd.DataFrame:
        pass


class PYMC_Model(Base_Modeler):
    def __init__(self, samples, chains, tuning, channel):
        super().__init__(samples, chains, tuning, channel)

    def fit_quantiles(self, data, quantiles):
        '''
        Fit the model with supplied data returning quantiles
        '''
        bin_width = 0.0001
        proteins, samples = self.mcmc_sample(data, bin_width=bin_width)

        bins = np.array(range(samples.shape[1])) * bin_width
        # scale counts by total, get cumsum
        quants = np.cumsum(samples / np.sum(samples, axis=1)[:, None], axis=1)

        quantiles = np.asarray(quantiles)
        idx = np.array([np.searchsorted(row, quantiles) for row in quants])
        idx = np.clip(idx, 0, len(bins) - 1)

        result = pd.DataFrame(bins[idx],
                              index=proteins,
                              columns=['{:.9g}'.format(q) for q in quantiles])
        result.index.name = "Protein ID"
        return result

    def fit_histogram(self, data, bin_width):
        '''
        Fit the model with supplied data returning histogram
        '''
        proteins, result = self.mcmc_sample(data, bin_width)

        result = pd.DataFrame(result,
                              index=proteins,
                              columns=[bin_width*i
                                       for i in range(result.shape[1])])
        result.index.name = "Protein ID"
        return result

    def mcmc_sample(self, data, bin_width):
        proteins, idx = get_proteins_and_indices(data)
        n_proteins = len(proteins)

        idx_j = jnp.array(idx, dtype=jnp.int32)
        n_j = jnp.array(data['sum'].values, dtype=jnp.float32)
        obs_j = jnp.array(data[self.channel].values, dtype=jnp.float32)

        def model(n, obs):
            tau = numpyro.sample('tau', dist.Gamma(7.5, 1.0))
            mu = numpyro.sample('mu', dist.Uniform(
                jnp.zeros(n_proteins),
                jnp.ones(n_proteins)).to_event(1))
            kappa = numpyro.sample('kappa', dist.Exponential(
                tau * jnp.ones(n_proteins)).to_event(1))
            alpha = mu[idx_j] * kappa[idx_j]
            beta_v = (1.0 - mu[idx_j]) * kappa[idx_j]
            with numpyro.plate('obs', len(n)):
                numpyro.sample('y', dist.BetaBinomial(alpha, beta_v, n), obs=obs)

        nuts_kernel = NUTS(model)
        mcmc = MCMC(
            nuts_kernel,
            num_samples=self.samples,
            num_warmup=self.tuning,
            num_chains=self.chains,
            # vmap all chains simultaneously — entire sampling loop stays on GPU,
            # CPU only launches once and waits for the final result
            chain_method='vectorized',
        )
        mcmc.run(jax.random.PRNGKey(0), n_j, obs_j)

        # shape: (chains * samples, n_proteins)
        mu_flat = np.array(mcmc.get_samples()['mu'])

        # Build histogram over [0, 1] for each protein
        num_bins = int(1 / bin_width)
        hist = np.zeros((n_proteins, num_bins), dtype=int)
        for i in range(n_proteins):
            vals = mu_flat[:, i]
            inds = np.floor(vals / bin_width).astype(int)
            inds[vals == 1.0] -= 1
            invalid = np.where((inds < 0) | (inds >= num_bins))
            if invalid[0].size != 0:
                raise ValueError(
                    f'μ sample out of [0, 1] bounds: {vals[invalid[0][0]]}'
                )
            np.add.at(hist[i], inds, 1)

        return proteins, hist
