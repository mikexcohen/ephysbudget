"""Ideal observers: one Fisher engine for all stages and code types.

For a stage problem with K contrasts (pair: K = 1) the engine returns the
K x K Fisher (Gram) matrix per event,

    F = Σ_{rfft k in band} (m_k / N) Re(R_k^H P_k^{-1} R_k),

i.e. Hotelling / linear Fisher information, the ideal observer for the
linear-Gaussian model, with P_k the per-bin noise cross-spectrum (exact for
the circulant noise of the simulation).

* NeuronProblem (neur, ℑ): closed form from the code.
* SourceProblem (dip, bg): population inputs per vertex. Shot noise is
  diagonal; the background is rank 1 across populations with spatial
  correlation C_s, so P_k^{-1} follows from Woodbury with the
  frequency-independent eigendecomposition B = M^{1/2} C_s M^{1/2}
  (noise.SourceNoise). Cost ~ O(n_v r) instead of O(n_v^3) per bin.
* SensorProblem (proj ... ceil): Σ_c psd_c[k] C_c has no shared
  eigenvectors across components, so each bin is a d x d solve (cheap for
  d <= 256; dense arrays work in a truncated range(L) basis).

Also: the feature-restricted observer (window means, the asymptote of the
empirical decoders), the windowed observer (data windows shorter than an
event, exact in the time domain), recoverable dimensions, and α_gen
(zero-shot and adapted).
"""
from __future__ import annotations

import numpy as np

from ..sim.model import NeuronProblem, SourceProblem, SensorProblem


# ---------------------------------------------------------------------------
def fisher(prob):
    """K x K Fisher matrix per event for any stage problem."""
    if isinstance(prob, NeuronProblem):
        return np.atleast_2d(prob.F)
    if isinstance(prob, SourceProblem):
        return fisher_source(prob)
    if isinstance(prob, SensorProblem):
        return fisher_sensor(prob)
    raise TypeError(type(prob))


def _sym(F):
    return 0.5 * (F + F.T)


def fisher_source(prob: SourceProblem):
    """Dip/bg-stage observer (population inputs per vertex).

    Δ_a(X, v, f) = area_v W_a[k, v] g_a[X] U_a(f) for terms a. With
    nX = drive_X area_v, m_v = Σ_X nX and z = W_eig^T M^{-1/2} Σ_X Δ(X, ·):
      Δ^H P^{-1} Δ = Σ_{X,v} |Δ|^2 / nX - Σ_i |z_i|^2 p γ_i / (1 + p γ_i).
    """
    nz = prob.noise
    w = prob.weights
    drive = nz.nX[:, 0] / prob.area[0]          # (n_pop,) per mm^2
    area = prob.area
    terms = prob.terms
    K = terms[0].W.shape[0]
    F = np.zeros((K, K))
    if nz.has_bg:
        sq = np.sqrt(nz.m)
        Zsp = [nz.W.T @ ((area / sq)[:, None] * t.W.T) for t in terms]
        p = nz.psd_q
        gam = nz.gamma
    for a, ta in enumerate(terms):
        for b, tb in enumerate(terms):
            Tab = np.real(np.conj(ta.U) * tb.U)          # (F,)
            T = (w * Tab).sum()
            pop = (ta.g * tb.g / drive).sum()
            F += pop * T * ((ta.W * area) @ tb.W.T)
            if nz.has_bg:
                sel = w > 0
                h = (p[sel, None] * gam[None, :]) / (1 + p[sel, None]
                                                     * gam[None, :])
                T2 = ((w[sel] * Tab[sel])[:, None] * h).sum(0)   # (r,)
                F -= ta.g.sum() * tb.g.sum() * (Zsp[a].T * T2) @ Zsp[b]
    return _sym(F)


def _stack(prob: SensorProblem):
    G = np.concatenate([G for G, _ in prob.terms], axis=1)    # d x mK
    S = np.stack([s for _, s in prob.terms])                  # m x F
    return G, S


def _bin_covs(noise, bins):
    Cs = np.stack([c.C for c in noise.comps])
    P = np.stack([c.psd[bins] for c in noise.comps])
    return np.einsum("cb,cij->bij", P, Cs)


def fisher_sensor(prob: SensorProblem, max_bytes=2e8):
    """Sensor-stage observer: per-bin d x d solves, batched."""
    G, S = _stack(prob)
    m = S.shape[0]
    K = G.shape[1] // m
    d = G.shape[0]
    bins = np.flatnonzero(prob.weights > 0)
    cplx = prob.noise.is_complex
    chunk = max(1, int(max_bytes / ((16 if cplx else 8) * d * d)))
    F = np.zeros((K, K))
    for i0 in range(0, len(bins), chunk):
        b = bins[i0:i0 + chunk]
        Sig = _bin_covs(prob.noise, b)
        X = np.linalg.solve(Sig, np.broadcast_to(G, (len(b),) + G.shape))
        Z = np.einsum("di,ndj->nij", G, X).reshape(len(b), m, K, m, K)
        coef = np.conj(S[:, None, b]) * S[None, :, b] * prob.weights[b]
        if not cplx:              # real noise: Z is real and symmetric
            coef = coef.real
        F += np.real(np.einsum("abn,nakbl->kl", coef, Z))
    return _sym(F)


def fisher_spectrum(prob: SensorProblem):
    """Per-bin contribution to F (pairs): (F,) array of d'^2 per bin."""
    G, S = _stack(prob)
    m = S.shape[0]
    if G.shape[1] != m:
        raise ValueError("fisher_spectrum is for K = 1")
    out = np.zeros(len(prob.weights))
    bins = np.flatnonzero(prob.weights > 0)
    for k in bins:
        Sig = _bin_covs(prob.noise, [k])[0]
        r = G @ S[:, k]
        out[k] = prob.weights[k] * np.real(np.conj(r) @ np.linalg.solve(Sig,
                                                                        r))
    return out


def bin_grams(prob: SensorProblem):
    """Per-bin K x K complex Gram matrices Γ_k = (m_k / N) R_k^H P_k^{-1} R_k
    over the band, so that Re Σ_k Γ_k = fisher(prob). Returns (Γ (nb, K, K),
    f (nb,) in bin units k, i.e. multiply by fs / n_t for Hz)."""
    G, S = _stack(prob)
    m = S.shape[0]
    K = G.shape[1] // m
    bins = np.flatnonzero(prob.weights > 0)
    out = np.zeros((len(bins), K, K), complex)
    for i, k in enumerate(bins):
        Sig = _bin_covs(prob.noise, [k])[0]
        R = sum(G[:, a * K:(a + 1) * K] * S[a, k] for a in range(m))
        out[i] = prob.weights[k] * (R.conj().T @ np.linalg.solve(Sig, R))
    return out, bins


# ---------------------------------------------------------------------------
def recoverable_dims(F, prior_cov=None, threshold=1.0):
    """Eigenvalues of Σz^{1/2} F Σz^{1/2} (descending) and how many exceed
    the threshold (d'^2 per unit latent per event)."""
    F = np.atleast_2d(F)
    if prior_cov is not None:
        L = np.linalg.cholesky(prior_cov)
        F = L.T @ F @ L
    ev = np.sort(np.linalg.eigvalsh(_sym(F)))[::-1]
    return ev, int((ev > threshold).sum())


# ---------------------------------------------------------------------------
def bin_matrix(n_t, n_bins):
    """(n_bins, n_t) window-mean operator."""
    edges = np.linspace(0, n_t, n_bins + 1).round().astype(int)
    B = np.zeros((n_bins, n_t))
    for b in range(n_bins):
        B[b, edges[b]:edges[b + 1]] = 1.0 / (edges[b + 1] - edges[b])
    return B


def feature_moments(prob: SensorProblem, n_bins, grid):
    """Mean contrasts (n_bins*d, K) and covariance (n_bins*d)^2 of
    window-mean features of band-filtered data (feature order: bin-major,
    then working coordinate)."""
    G, S = _stack(prob)
    m = S.shape[0]
    K = G.shape[1] // m
    d = G.shape[0]
    Bh = np.fft.rfft(bin_matrix(grid.n_t, n_bins), axis=-1)   # (nb, F)
    w = prob.weights
    # mean: φ_b = Σ_k w_k Re(conj(Bh_b(k)) Δ_k)
    mu = np.zeros((n_bins, d, K))
    for a in range(m):
        c = (w * np.conj(Bh) * S[a]).real                       # (nb, F)
        mu += c.sum(1)[:, None, None] * G[:, a * K:(a + 1) * K][None]
    # cov of real features: Σ_k (m_k/N) Re(P_k[i,j] conj(Bh_b) Bh_c)
    cov = 0.0
    for comp in prob.noise.comps:
        T = np.einsum("f,bf,cf->bc", w * comp.psd, np.conj(Bh), Bh)
        cov = cov + np.kron(T, comp.C).real
    return mu.reshape(n_bins * d, K), cov


def fisher_features(prob: SensorProblem, n_bins, grid):
    """Feature-restricted ideal observer: Fisher matrix of window-mean
    features (what the empirical decoders see)."""
    mu, cov = feature_moments(prob, n_bins, grid)
    # band-passed data have zero trial mean, so the window means sum to
    # zero: the covariance is singular along directions that carry no
    # signal either -> pseudo-inverse
    lam, V = np.linalg.eigh(0.5 * (cov + cov.T))
    keep = lam > lam.max() * 1e-12
    z = V[:, keep].T @ mu
    return _sym(z.T @ (z / lam[keep, None]))


def fisher_windows(prob: SensorProblem, grid, bin_s=0.005, max_s=0.5,
                   remove_mean=True):
    """Ideal observer of data windows shorter than the event (pairs):
    d'^2 of every window of n bins (n = 1 ... max_s / bin_s) at every start.

    The data are sums of the raw samples over bins of ``bin_s`` (bin
    sums are a statistic of the window, so binning can only lose
    information; the loss is negligible when the response is smooth on the
    bin scale). The noise covariance in time is exact for the circulant
    noise of the simulation: R(τ) = E[x_{t+τ} x_t^T] = Σ_c irfft(psd_c)(τ)
    C_c. ``remove_mean``: the window mean of every working coordinate is
    unknown (an offset with infinite variance), the windowed counterpart of
    the analysis band dropping DC. Unbinned, the full window then gives
    exactly fisher(prob) when the band drops only DC.

    The noise is stationary, so one Cholesky factor of the longest window
    serves every start, and its leading blocks serve every shorter window.
    Cost: O((n d)^3 / 3), memory (n d)^2 floats.

    Returns (D, n_bins): D[i, t0] is d'^2 of the window of n_bins[i] bins
    starting at bin t0 (all n_t / bin starts, circular).
    """
    from scipy.linalg import cholesky, solve_triangular
    G, S = _stack(prob)
    if G.shape[1] != S.shape[0]:
        raise ValueError("fisher_windows is for pairs (K = 1)")
    N = grid.n_t
    w = int(round(bin_s * grid.fs))
    if w < 1 or N % w or abs(w - bin_s * grid.fs) > 1e-6:
        raise ValueError("bin_s must be a whole number of samples "
                         "that divides the event window")
    nb = N // w
    n = min(int(round(max_s / bin_s)), nb)
    d = G.shape[0]
    # signal (mean difference) in time, binned: (d, nb)
    s = np.fft.irfft(G @ S, n=N, axis=-1)
    sb = s.reshape(d, nb, w).sum(-1)
    # binned lag covariance R_b(q) = Σ_δ (w - |δ|) R(q w + δ)
    delta = np.arange(-(w - 1), w)
    tri = (w - np.abs(delta)).astype(float)
    lags = np.arange(-(n - 1), n)
    idx = (lags[:, None] * w + delta[None, :]) % N
    R = np.zeros((len(lags), d, d))
    for c in prob.noise.comps:
        if np.iscomplexobj(c.C):
            raise ValueError("component covariances must be real")
        rb = (np.fft.irfft(c.psd, n=N)[idx] * tri).sum(1)
        R += rb[:, None, None] * c.C
    # covariance of the longest window, time-major: block (i, j) = R_b(i-j)
    C = np.empty((n * d, n * d))
    for i in range(n):
        for j in range(n):
            C[i * d:(i + 1) * d, j * d:(j + 1) * d] = R[i - j + n - 1]
    L = cholesky(C, lower=True, overwrite_a=True, check_finite=False)
    del C
    seg = (np.arange(nb)[None, :] + np.arange(n)[:, None]) % nb   # (n, nb)
    X = sb[:, seg].transpose(1, 0, 2).reshape(n * d, nb)
    Z = solve_triangular(L, X, lower=True, check_finite=False)
    Z = Z.reshape(n, d, nb)
    D = np.cumsum((Z ** 2).sum(1), axis=0)                     # (n, nb)
    if remove_mean:
        U = np.tile(np.eye(d), (n, 1))
        ZU = solve_triangular(L, U, lower=True,
                              check_finite=False).reshape(n, d, d)
        Suu = np.cumsum(np.einsum("jai,jak->jik", ZU, ZU), axis=0)
        Sus = np.cumsum(np.einsum("jai,jat->jit", ZU, Z), axis=0)
        for i in range(n):
            D[i] -= np.einsum("it,it->t", Sus[i],
                              np.linalg.solve(Suu[i], Sus[i]))
    return D, np.arange(1, n + 1)


# ---------------------------------------------------------------------------
# α_gen: generalization to new subjects (pairs)
class _SubjectData:
    """One subject's means and noise in a common real-Fourier feature space.

    Coordinates: the array's ref-free channel coordinates (common to all
    subjects); cleaned problems are mapped back with their basis (so the
    noise covariance is singular outside the kept subspace and the
    subject's own ideal observer uses its cleaned coordinates). Per in-band
    bin k the features are sqrt(w_k) [Re X_k; Im X_k] (Re only for real
    bins); their noise covariance is P_k for each part."""

    def __init__(self, prob: SensorProblem, mean_terms):
        self.prob = prob
        w = prob.weights
        self.bins = np.flatnonzero(w > 0)
        B = np.eye(prob.d) if prob.basis is None else prob.basis
        self.B = B
        # class means (n_alt, D) in common coords
        mu_f = sum(np.einsum("da,f->adf", B @ (B.T @ G), s)
                   for G, s in mean_terms)                   # (n_alt, d, F)
        self.mu = self._real(mu_f)
        self.d_common = B.shape[0]

    def _real(self, Xf):
        """(..., d, F) complex -> (..., D) real features."""
        w = self.prob.weights[self.bins]
        Xb = Xf[..., self.bins] * np.sqrt(w)
        F = len(self.prob.weights)
        real_bin = (self.bins == 0) | (self.bins == F - 1)
        parts = [Xb.real, Xb.imag[..., ~real_bin]]
        # (..., d, nb) -> (..., nb * d): block i = bin i (order of blocks())
        return np.concatenate([np.moveaxis(q, -1, -2).reshape(
            q.shape[:-2] + (-1,)) for q in parts], axis=-1)

    def blocks(self):
        """Yield (slice, P_k) for every feature block (common coords)."""
        d = self.d_common
        F = len(self.prob.weights)
        real_bin = (self.bins == 0) | (self.bins == F - 1)
        nre = len(self.bins)
        Pb = _bin_covs(self.prob.noise, self.bins)       # in prob coords
        for i, k in enumerate(self.bins):
            yield slice(i * d, (i + 1) * d), Pb[i]
        j = 0
        for i, k in enumerate(self.bins):
            if not real_bin[i]:
                yield slice((nre + j) * d, (nre + j + 1) * d), Pb[i]
                j += 1


def _apply_inv(sd: _SubjectData, X):
    """Σ_s^+ X block-wise (pseudo-inverse via the cleaned coordinates).
    X (D, r)."""
    B = sd.B
    out = np.zeros_like(X)
    for sl, P in sd.blocks():
        out[sl] = B @ np.linalg.solve(P, B.T @ X[sl])
    return out


def _quad(sd: _SubjectData, w):
    """w^T Σ_s w."""
    B = sd.B
    tot = 0.0
    for sl, P in sd.blocks():
        v = B.T @ w[sl]
        tot += v @ P @ v
    return tot


def _signed_d2(proj, var):
    """d'|d'| of a fixed decoder: a decoder whose output flips polarity in a
    subject performs below chance there and must not be credited."""
    return float(np.sign(proj) * proj ** 2 / var)


def alpha_gen(subject_problems, subject_means, ridge=1e-9, n_train=None,
              n_draws=1, seed=0):
    """α_gen⁰ (zero-shot, pooled LDA, leave-one-subject-out) and α_genᵃ
    (adapted: w_s = Σ_s^+ Δ̄ with the target's own noise covariance) for a
    pair code.

    subject_problems: [SensorProblem] per subject (same array, ceil stage);
    subject_means: [mean sensor terms per alternative] per subject.
    n_train: number of training subjects (default: all others); with fewer,
    each target is scored with n_draws random training sets drawn from the
    other subjects. n_train = 1 is one-to-one transfer (Σ_pool = Σ_j).
    Per-subject d'^2 of the fixed decoders are signed (d'|d'|; negative =
    polarity reversed, below chance) and averaged over draws.
    Returns dict(zero_shot, adapted, ideal (per subject), d2_zero_shot,
    d2_adapted (per subject))."""
    if any(p.noise.is_complex for p in subject_problems):
        raise NotImplementedError("alpha_gen: complex cross-spectra "
                                  "(ECoG/LFP) are not supported yet")
    S = [_SubjectData(p, m) for p, m in zip(subject_problems, subject_means)]
    n = len(S)
    if S[0].mu.shape[0] != 2:
        raise ValueError("alpha_gen is implemented for pairs")
    n_train = n - 1 if n_train is None else int(n_train)
    if not 1 <= n_train <= n - 1:
        raise ValueError(f"n_train must be in 1..{n - 1}")
    if n_train == n - 1:
        n_draws = 1
    rng = np.random.default_rng(seed)
    D = S[0].mu.shape[1]
    delta = np.array([s.mu[1] - s.mu[0] for s in S])          # (n, D)
    ideal = np.array([delta[i] @ _apply_inv(S[i], delta[i][:, None])[:, 0]
                      for i in range(n)])
    d2_zs, d2_ad = np.zeros(n), np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for _ in range(n_draws):
            tr = others if n_train == n - 1 else \
                list(rng.choice(others, n_train, replace=False))
            dbar = delta[tr].mean(0)
            # zero-shot: Σ_pool = mean_j Σ_j (block-diag) + U U^T (class-
            # mean spread across training subjects), Woodbury
            mus = np.stack([S[j].mu for j in tr])             # (k, 2, D)
            U = (mus - mus.mean(0)).reshape(-1, D).T / \
                np.sqrt(mus.shape[0] * 2)
            Bp = _PooledBlocks([S[j] for j in tr], ridge)
            Binv_d = Bp.solve(dbar[:, None])[:, 0]
            Binv_U = Bp.solve(U)
            small = np.eye(U.shape[1]) + U.T @ Binv_U
            w0 = Binv_d - Binv_U @ np.linalg.solve(small, U.T @ Binv_d)
            d2_zs[i] += _signed_d2(w0 @ delta[i], _quad(S[i], w0)) / n_draws
            # adapted: target's own noise covariance, training-mean Δ
            wa = _apply_inv(S[i], dbar[:, None])[:, 0]
            d2_ad[i] += _signed_d2(wa @ delta[i], _quad(S[i], wa)) / n_draws
    return dict(zero_shot=float(d2_zs.mean() / ideal.mean()),
                adapted=float(d2_ad.mean() / ideal.mean()),
                ideal=ideal, d2_zero_shot=d2_zs, d2_adapted=d2_ad)


class _PooledBlocks:
    """Block-diagonal mean noise covariance of several subjects (common
    coordinates, cleaned subjects contribute B P B^T)."""

    def __init__(self, subjects, ridge):
        self.blocks = None
        acc = []
        for sd in subjects:
            blks = [(sl, sd.B @ P @ sd.B.T) for sl, P in sd.blocks()]
            if not acc:
                acc = [[sl, M] for sl, M in blks]
            else:
                for a, (sl, M) in zip(acc, blks):
                    a[1] = a[1] + M
        n = len(subjects)
        self.blocks = []
        for sl, M in acc:
            M = M / n
            M = M + ridge * np.trace(M) / len(M) * np.eye(len(M))
            self.blocks.append((sl, M))

    def solve(self, X):
        out = np.zeros_like(X)
        for sl, M in self.blocks:
            out[sl] = np.linalg.solve(M, X[sl])
        return out
