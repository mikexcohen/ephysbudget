"""Conversions between d'^2, bits, accuracy, AUC, data needed, dB.

Rules:
* d'^2 is the internal measure. It adds over independent events only
  when they observe the same state (a persistent state); for one decision
  per event, convert each event's d'^2 to accuracy or bits.
* Bits saturate per decision. Convert per event, then multiply by
  events_per_s. Never convert summed d'^2 to bits.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(80)
LN2 = np.log(2.0)


# ---------------------------------------------------------------------------
def bits_binary(d2):
    """Mutual information (bits per event) of a binary, equal-prior,
    equal-covariance Gaussian decision with discriminability d'^2.

    The log-likelihood ratio L ~ N(d'^2/2, d'^2) under class 1 and
    I = 1 - E[log2(1 + exp(-L))] (Gauss-Hermite quadrature)."""
    d2 = np.asarray(d2, float)
    mu = d2[..., None] / 2
    sd = np.sqrt(np.maximum(d2, 0))[..., None]
    L = mu + np.sqrt(2) * sd * _GH_X
    e = (np.logaddexp(0, -L) / LN2 * _GH_W).sum(-1) / np.sqrt(np.pi)
    return np.clip(1.0 - e, 0.0, 1.0)


def d2_from_bits_binary(bits):
    """Inverse of bits_binary (bits in [0, 1))."""
    from scipy.optimize import brentq
    b = float(bits)
    if b <= 0:
        return 0.0
    return brentq(lambda d2: bits_binary(d2) - b, 0.0, 1e4)


def bits_latent(F, prior_cov=None):
    """Bits per event for a K-dim latent code with Gaussian prior Σz and
    Fisher matrix F (linear-Gaussian): ½ log2 det(I + Σz F)."""
    F = np.atleast_2d(F)
    if prior_cov is None:
        prior_cov = np.eye(F.shape[0])
    L = np.linalg.cholesky(prior_cov)
    ev = np.linalg.eigvalsh(L.T @ F @ L)
    return 0.5 * float(np.log2(1 + np.maximum(ev, 0)).sum())


def latent_spectrum(F, prior_cov=None):
    """Per-dimension eigenvalues of Σz F (descending) and their bits."""
    F = np.atleast_2d(F)
    if prior_cov is None:
        prior_cov = np.eye(F.shape[0])
    L = np.linalg.cholesky(prior_cov)
    ev = np.sort(np.maximum(np.linalg.eigvalsh(L.T @ F @ L), 0))[::-1]
    return ev, 0.5 * np.log2(1 + ev)


def bits_multiclass(G, n_mc=20000, seed=0):
    """Mutual information (bits per event) between an equiprobable class
    and a Gaussian observation, from the Gram matrix G of the whitened
    contrasts vs class 0 (K = n_classes - 1). Monte Carlo."""
    G = np.atleast_2d(G)
    K = G.shape[0]
    lam, V = np.linalg.eigh(0.5 * (G + G.T))
    E = V * np.sqrt(np.maximum(lam, 0))            # rows: class means 1..K
    mu = np.vstack([np.zeros(K), E])               # (C, K)
    C = K + 1
    rng = np.random.default_rng(seed)
    n = max(n_mc // C, 1)
    total = 0.0
    for c in range(C):
        x = mu[c] + rng.standard_normal((n, K))
        ll = -0.5 * ((x[:, None, :] - mu[None]) ** 2).sum(-1)   # (n, C)
        lse = np.logaddexp.reduce(ll - ll[:, [c]], axis=1)
        total += (lse / LN2).mean()
    return float(np.log2(C) - total / C)


# ---------------------------------------------------------------------------
def accuracy_from_d(d):
    """Bayes accuracy for two equal-prior classes: Φ(d'/2)."""
    return norm.cdf(np.asarray(d, float) / 2)


def d_from_accuracy(acc):
    return 2 * norm.ppf(np.clip(acc, 1e-9, 1 - 1e-9))


def auc_from_d(d):
    """AUC of the optimal linear score: Φ(d'/√2)."""
    return norm.cdf(np.asarray(d, float) / np.sqrt(2))


def d_from_auc(auc):
    return np.sqrt(2) * norm.ppf(np.clip(auc, 1e-9, 1 - 1e-9))


# ---------------------------------------------------------------------------
def data_needed(d2_target, d2_per_s):
    """Seconds of data for a target d'^2 at a rate in d'^2/s."""
    r = np.asarray(d2_per_s, float)
    with np.errstate(divide="ignore"):
        return np.where(r > 0, d2_target / r, np.inf)


def to_db(x):
    return 10.0 * np.log10(np.asarray(x, float))


def from_db(db):
    return 10.0 ** (np.asarray(db, float) / 10.0)
