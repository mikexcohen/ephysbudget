"""Cognitive noise: trial-to-trial variability of the code itself.   [H3]

On each event the code is expressed as b * a * mu_s(t - tau):
  * a ~ N(1, cv^2)        amplitude (gain) variability
  * tau ~ N(0, jitter^2)  latency jitter shared by the whole code
  * b ~ Bernoulli(1 - p)  lapses (no code at all on a fraction p of events)
with the noise of the stage unchanged. One severity kappa scales all three
(``CognitiveNoise.at``), following the paper.

The data are no longer Gaussian, so two observers are computed:

* the ideal observer: the likelihood ratio marginalised over a, tau and b
  (exact). It can use the non-phase-locked part of the response as well.
* the linear decoder of the time-locked data: the LDA direction of the
  exact first and second moments (``linear_fisher``, the Gaussian
  approximation). Jitter smears the mean (phase-locked part) and moves the
  rest into the covariance.
Both are measured by Monte Carlo as the accuracy-equivalent
d'^2 = (2 Phi^-1(accuracy))^2, which equals d'^2 for Gaussian data
(``accuracy_d2``).

Both work from per-bin Gram matrices Γ_k (K x K, complex; K templates, one
per alternative, each against no code): the projections
z_k = (templates)^H P_k^{-1} x_k are sufficient statistics, so everything
else in the data is irrelevant. Convention: with Γ_k summed over bins,
d'^2(s, s') = c^T Re(Σ Γ_k) c, c = e_s - e_s' (observers.bin_grams and
spikes.mua_bin_grams). In this model z_k ~ CN(β_k Γ~_k e_s, Γ~_k) with
Γ~ = Γ / 2 and β_k = b a exp(-i ω_k tau).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm


@dataclass(frozen=True)
class CognitiveNoise:
    cv: float = 0.0          # SD of the gain a (mean 1)
    jitter_s: float = 0.0    # SD of the latency tau (s)
    lapse: float = 0.0       # probability of no code

    @classmethod
    def at(cls, kappa, cv=0.5, jitter_s=0.05, lapse=0.25):
        """Severity kappa in [0, 1]: all three scale with kappa (the
        defaults give their values at kappa = 1)."""
        return cls(kappa * cv, kappa * jitter_s, kappa * lapse)


def trim_bins(gram, f, tol=1e-9):
    """Drop the bins that carry a fraction < tol of the templates' energy
    (they add noise only)."""
    e = np.real(np.einsum("kss->k", gram))
    order = np.argsort(e)
    drop = order[np.cumsum(e[order]) < tol * e.sum()]
    keep = np.setdiff1d(np.arange(len(f)), drop)
    return gram[keep], f[keep]


# ---------------------------------------------------------------------------
def _linear_moments(G, w, cn, pair):
    """Pooled covariance C and class means in real coordinates
    y = [Re z; Im z] (z flattened bin-major), z ~ model with Γ~ = G."""
    nb, K, _ = G.shape
    phi = lambda x: np.exp(-0.5 * (x * cn.jitter_s) ** 2)
    q, s2 = 1 - cn.lapse, 1 + cn.cv ** 2
    n = nb * K
    R = np.zeros((n, n), complex)           # noise: circular, blockdiag Γ~
    for k in range(nb):
        R[k * K:(k + 1) * K, k * K:(k + 1) * K] = G[k]
    P = np.zeros((n, n), complex)
    idx = np.repeat(np.arange(nb), K)
    means = []
    for s in pair:
        V = G[:, :, s].reshape(-1)
        m = np.repeat(q * phi(w), K) * V
        Ebb = q * s2 * phi(w[:, None] - w[None, :])     # E[β_k conj β_l]
        Ebp = q * s2 * phi(w[:, None] + w[None, :])     # E[β_k β_l]
        R += 0.5 * (Ebb[np.ix_(idx, idx)] * np.outer(V, V.conj())
                    - np.outer(m, m.conj()))
        P += 0.5 * (Ebp[np.ix_(idx, idx)] * np.outer(V, V) - np.outer(m, m))
        means.append(np.concatenate([m.real, m.imag]))
    C = np.block([[0.5 * np.real(R + P), 0.5 * np.imag(P - R)],
                  [0.5 * np.imag(P - R).T, 0.5 * np.real(R - P)]])
    return C, means


def linear_fisher(gram, f, cn: CognitiveNoise, pair=(0, 1)):
    """Linear Fisher information (Gaussian approximation) between templates
    pair[0] and pair[1]: Δm^T C^-1 Δm with the pooled covariance."""
    C, (m0, m1) = _linear_moments(0.5 * np.asarray(gram),
                                  2 * np.pi * np.asarray(f), cn, list(pair))
    dm = m0 - m1
    return float(dm @ np.linalg.solve(C, dm))


# ---------------------------------------------------------------------------
def _log_lik(r, E, cv):
    """log E_a[exp(a r - a^2 E)], a ~ N(1, cv^2) (r: (..., n_tau))."""
    if cv == 0:
        return r - E
    s2 = cv ** 2
    return (s2 * r ** 2 + 2 * (r - E)) / (2 + 4 * s2 * E) \
        - 0.5 * np.log1p(2 * s2 * E)


def _d2_from_err(p_err):
    if p_err <= 0:
        return np.inf
    return float((2 * norm.ppf(1 - p_err)) ** 2) if p_err < 0.5 else 0.0


def accuracy_d2(gram, f, cn: CognitiveNoise, pair=(0, 1), n_mc=200_000,
                seed=0, batch=5000):
    """Accuracy-equivalent d'^2, (2 Phi^-1(accuracy))^2, of the ideal
    observer and of the linear decoder (LDA direction of linear_fisher,
    threshold midway between the class means) between templates pair[0]
    and pair[1], equal priors, on the same Monte Carlo events. Lapses are
    exact: on a lapse the data carry no information (error 1/2); the Monte
    Carlo covers the events with the code. Returns dict(ideal, linear,
    err_ideal, err_linear)."""
    G = 0.5 * np.asarray(gram)                          # Γ~
    f = np.asarray(f, float)
    nb, K, _ = G.shape
    w = 2 * np.pi * f
    pair = list(pair)
    E = np.real(np.einsum("kss->s", G))[pair]           # (2,)
    Lc = np.linalg.cholesky(G + 1e-12 * np.abs(G).max() * np.eye(K))
    C, (m0, m1) = _linear_moments(G, w, cn, pair)
    wl = np.linalg.solve(C, m0 - m1)
    thr = wl @ (m0 + m1) / 2
    if cn.jitter_s > 0:
        step = min(cn.jitter_s / 5, 1 / (20 * f.max()))
        n_half = int(np.ceil(4 * cn.jitter_s / step))
        tau = step * np.arange(-n_half, n_half + 1)
        lp = -0.5 * (tau / cn.jitter_s) ** 2
        lp -= logsumexp(lp)
    else:
        tau, lp = np.zeros(1), np.zeros(1)
    Etau = np.exp(1j * w[:, None] * tau[None, :])        # (nb, n_tau)
    lq = np.log1p(-cn.lapse)
    lpl = np.log(cn.lapse) if cn.lapse > 0 else -np.inf
    rng = np.random.default_rng(seed)
    err_i = err_l = done = 0
    while done < n_mc:
        n = min(batch, n_mc - done)
        truth = rng.integers(0, 2, n)
        a = 1 + cn.cv * rng.standard_normal(n)
        t0 = cn.jitter_s * rng.standard_normal(n)
        beta = a[:, None] * np.exp(-1j * w[None, :] * t0[:, None])  # (n, nb)
        u = (rng.standard_normal((n, nb, K))
             + 1j * rng.standard_normal((n, nb, K))) / np.sqrt(2)
        z = np.einsum("kij,nkj->nki", Lc, u)
        sidx = np.array(pair)[truth]
        z += beta[:, :, None] * G[:, :, sidx].transpose(2, 0, 1)
        ll = []
        for j, s in enumerate(pair):
            r = 2 * np.real(z[:, :, s] @ Etau)          # (n, n_tau)
            lam = logsumexp(lp[None, :] + _log_lik(r, E[j], cn.cv), axis=1)
            ll.append(np.logaddexp(lpl, lq + lam))
        err_i += int(((ll[1] > ll[0]).astype(int) != truth).sum())
        y = np.concatenate([z.reshape(n, -1).real, z.reshape(n, -1).imag], 1)
        err_l += int(((y @ wl < thr).astype(int) != truth).sum())
        done += n
    pe_i = 0.5 * cn.lapse + (1 - cn.lapse) * err_i / n_mc
    pe_l = 0.5 * cn.lapse + (1 - cn.lapse) * err_l / n_mc
    return dict(ideal=_d2_from_err(pe_i), linear=_d2_from_err(pe_l),
                err_ideal=pe_i, err_linear=pe_l)
