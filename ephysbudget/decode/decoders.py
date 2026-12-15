"""Empirical decoders and the η decomposition.   [H4]

η(D, n) = η_class(D) · η_data(D, n):
* η_class: best decoder of class D with unlimited data relative to the
  ideal observer. For linear decoders on window-mean features it is the
  feature-restricted ideal observer over the full ideal observer
  (observers.fisher_features / fisher); = 1 only if the features are
  sufficient.
* η_data: empirical d'^2 at n seconds of training data relative to that
  asymptote (-> 1 as n -> ∞).

Empirical d' is estimated from the AUC of the decoder's held-out scores,
d' = √2 Φ^{-1}(AUC) (less noisy than accuracy). Training data are given in
seconds of recording (events = seconds x events_per_s, split over classes).
Pairs only for now.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .information import d_from_auc
from .observers import (_stack, bin_matrix, feature_moments, fisher,
                        fisher_features)


def window_features(X, n_bins):
    """(n, d, n_t) -> (n, n_bins * d) window means (bin-major, as in
    observers.feature_moments)."""
    B = bin_matrix(X.shape[-1], n_bins)
    return np.einsum("bt,ndt->nbd", B, X).reshape(len(X), -1)


def make_decoder(name="lda"):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if name == "lda_plain":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=None)
    if name == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=2000))
    raise ValueError(f"unknown decoder {name!r}")


def sample_features(model, code, n_per_class, stage="ceil", arr=None,
                    sw=None, n_bins=10, seed=0, batch=200):
    """Window-mean features of simulated events, sampled in batches."""
    rng = np.random.default_rng(seed)
    feats, ys = [], []
    left = n_per_class
    while left > 0:
        k = min(batch, left)
        X, y, _ = model.sample(code, k, stage, arr, sw,
                               seed=int(rng.integers(1 << 31)))
        feats.append(window_features(X, n_bins))
        ys.append(y)
        left -= k
    return np.concatenate(feats), np.concatenate(ys)


def empirical_d2(Ftr, ytr, Fte, yte, decoder="lda"):
    clf = make_decoder(decoder).fit(Ftr, ytr)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(yte, clf.decision_function(Fte))
    return float(d_from_auc(auc) ** 2 * np.sign(auc - 0.5)), float(auc)


def learning_curve(model, code, arr=None, stage="ceil", sw=None,
                   train_seconds=None, decoder=None, n_bins=None,
                   n_test_per_class=None, seed=0):
    """Empirical d'^2 vs seconds of training data, and the η decomposition.

    Returns dict(seconds, d2_emp, auc, d2_features (asymptote), d2_ceil,
    eta_class, eta_data (array), eta (array), decoder, n_bins,
    raudys_pikelis (predicted d'^2 per n))."""
    dp = model.p.decoder
    train_seconds = np.asarray(dp.train_seconds if train_seconds is None
                               else train_seconds, float)
    decoder = decoder or dp.decoder
    n_bins = n_bins or dp.n_bins
    n_test = n_test_per_class or dp.n_test_per_class
    if code.kind != "discrete" or code.K != 1:
        raise ValueError("learning curves are implemented for pairs")
    prob = model.problem(stage, code, arr, sw)
    d2_ceil = float(fisher(prob)[0, 0])
    d2_feat = float(fisher_features(prob, n_bins, model.grid)[0, 0])
    n_per = np.maximum(1, np.round(train_seconds * code.events_per_s
                                   / code.n_alt).astype(int))
    Fte, yte = sample_features(model, code, n_test, stage, arr, sw, n_bins,
                               seed=seed + 1)
    Fall, yall = sample_features(model, code, int(n_per.max()), stage, arr,
                                 sw, n_bins, seed=seed + 2)
    d2_emp, aucs = [], []
    for n in n_per:
        sel = np.concatenate([np.flatnonzero(yall == c)[:n]
                              for c in range(code.n_alt)])
        d2, auc = empirical_d2(Fall[sel], yall[sel], Fte, yte, decoder)
        d2_emp.append(d2)
        aucs.append(auc)
    d2_emp = np.array(d2_emp)
    p = Fte.shape[1]
    return dict(seconds=train_seconds, n_per_class=n_per, d2_emp=d2_emp,
                auc=np.array(aucs), d2_features=d2_feat, d2_ceil=d2_ceil,
                eta_class=d2_feat / d2_ceil, eta_data=d2_emp / d2_feat,
                eta=d2_emp / d2_ceil, decoder=decoder, n_bins=n_bins,
                n_features=p,
                raudys_pikelis=np.array([raudys_pikelis(d2_feat, p, n)
                                         for n in n_per]))


def raudys_pikelis(d2, p, n_per_class):
    """Expected d'^2 of the plug-in Fisher LDA (no shrinkage) trained on
    n_per_class events per class with p features, for true Mahalanobis
    d'^2 (Raudys & Pikelis 1980; Deev's asymptotics as summarized by
    Raudys & Jain 1991):

        P_err ≈ Φ(-(δ/2) / sqrt(T_μ T_Σ)),
        T_μ = 1 + 2p / (n δ^2),   T_Σ = 1 + p / (2n - p),

    returned as the equivalent d'^2 = δ^2 / (T_μ T_Σ). An approximate
    check for the learning curves (shrinkage LDA does better when
    p ~ n); NaN when 2n <= p."""
    n = float(n_per_class)
    if 2 * n <= p or d2 <= 0:
        return np.nan
    Tmu = 1 + 2 * p / (n * d2)
    Tsig = 1 + p / (2 * n - p)
    return d2 / (Tmu * Tsig)


def eta_summary(lc, seconds=None):
    """η entries for Budget.eta at one training size (default: largest)."""
    i = -1 if seconds is None else int(np.argmin(np.abs(lc["seconds"]
                                                         - seconds)))
    return dict(eta=float(lc["eta"][i]), eta_class=float(lc["eta_class"]),
                eta_data=float(lc["eta_data"][i]),
                train_seconds=float(lc["seconds"][i]), decoder=lc["decoder"],
                n_bins=lc["n_bins"])


# ---------------------------------------------------------------------------
# Feature-space simulation with non-Gaussian parts (cognitive noise, sparse
# blinks). Window-mean features are linear in the data, so they can be drawn
# directly: Gaussian noise from feature_moments, plus per-event code
# variability (decode.cognitive model: gain a, latency tau, lapses) and
# sparse blinks with a fixed topography. Trained linear decoders are scored
# semi-analytically: given the non-Gaussian parts of an event, the Gaussian
# part of its score is exactly normal, so accuracy = mean of Phi over draws
# of the non-Gaussian parts (no held-out data needed).

@dataclass(frozen=True)
class Blinks:
    """Sparse eye blinks: Poisson in time, Gaussian waveform, log-normal
    peak amplitude at the electrode where the blink topography is largest.
    Defaults: 18 per minute, 100 µV median peak, 200 ms FWHM (RMS about
    20 µV, the Gaussian blink noise of BodyParams)."""
    rate_hz: float = 0.3
    amp_uV: float = 100.0
    amp_sd_log: float = 0.3
    fwhm_s: float = 0.2


def feature_means(prob, n_bins, grid, taus=(0.0,)):
    """Mean contrasts of window-mean features for the code delayed by each
    tau: (n_tau, n_bins*d, K) (tau = 0 equals feature_moments)."""
    G, S = _stack(prob)
    m = S.shape[0]
    K = G.shape[1] // m
    d = G.shape[0]
    Bh = np.fft.rfft(bin_matrix(grid.n_t, n_bins), axis=-1)       # (nb, F)
    ph = np.exp(-2j * np.pi * np.outer(taus, grid.f))              # (nt, F)
    mu = np.zeros((len(taus), n_bins, d, K))
    for a in range(m):
        c = np.einsum("f,bf,tf->tb", prob.weights * S[a], np.conj(Bh),
                      ph).real                                    # (nt, nb)
        mu += c[:, :, None, None] * G[:, a * K:(a + 1) * K][None, None]
    return mu.reshape(len(taus), n_bins * d, K)


def blink_windows(grid, n_bins, fwhm_s):
    """(n_t, n_bins): window means of the band-passed unit blink waveform
    for every onset sample (periodic window, as the sampler)."""
    sd = fwhm_s / (2 * np.sqrt(2 * np.log(2)))
    t = (np.arange(grid.n_t) - grid.n_t // 2) / grid.fs
    x = np.fft.irfft(np.fft.rfft(np.exp(-0.5 * (t / sd) ** 2)) * grid.band,
                     n=grid.n_t)
    x = np.roll(x, -grid.n_t // 2)                     # peak at sample 0
    X = np.stack([np.roll(x, k) for k in range(grid.n_t)])
    return X @ bin_matrix(grid.n_t, n_bins).T


class FeatureSim:
    """Window-mean features of a pair (templates pair[0], pair[1] of a
    problem whose contrasts are each code against no code, as in
    decode.cognitive), with Gaussian noise (prob.noise), cognitive noise
    `cn` and optional sparse blinks with topography `blink_topo` (d,)."""

    def __init__(self, prob, grid, n_bins=10, cn=None, blinks=None,
                 blink_topo=None, pair=(0, 1), tau_step=0.001):
        from .cognitive import CognitiveNoise
        self.cn = cn or CognitiveNoise()
        self.blinks, self.grid, self.n_bins = blinks, grid, n_bins
        js = self.cn.jitter_s
        n_half = int(np.ceil(4 * js / tau_step)) if js > 0 else 0
        self.tau = tau_step * np.arange(-n_half, n_half + 1)
        p = np.exp(-0.5 * (self.tau / js) ** 2) if js > 0 else np.ones(1)
        self.p_tau = p / p.sum()
        self.mu = feature_means(prob, n_bins, grid, self.tau)[:, :, list(pair)]
        _, cov = feature_moments(prob, n_bins, grid)
        lam, V = np.linalg.eigh(0.5 * (cov + cov.T))
        keep = lam > lam.max() * 1e-12
        self.cov_g = cov
        self.L = V[:, keep] * np.sqrt(lam[keep])
        self.D = cov.shape[0]
        if blinks is not None:
            self.W = blink_windows(grid, n_bins, blinks.fwhm_s)
            self.topo = np.asarray(blink_topo, float)
            self.n_blink = blinks.rate_hz * grid.n_t / grid.fs  # per event

    # ------------------------------------------------------------ draws
    def _code(self, s, n, rng):
        """(n,) gain incl. lapses and (n,) tau indices for class s."""
        cn = self.cn
        a = (1 + cn.cv * rng.standard_normal(n)) * \
            (rng.random(n) >= cn.lapse)
        ti = rng.choice(len(self.tau), n, p=self.p_tau)
        return a, ti

    def _blinks(self, n, rng):
        """(n, n_bins) blink window means (sum over the event's blinks)."""
        out = np.zeros((n, self.n_bins))
        if self.blinks is None:
            return out
        b = self.blinks
        k = rng.poisson(self.n_blink, n)
        ev = np.repeat(np.arange(n), k)
        on = rng.integers(0, self.grid.n_t, len(ev))
        amp = b.amp_uV * np.exp(b.amp_sd_log * rng.standard_normal(len(ev)))
        np.add.at(out, ev, amp[:, None] * self.W[on])
        return out

    def sample(self, n_per_class, rng):
        """X (2n, D), y (2n,)."""
        X, y = [], []
        for s in (0, 1):
            a, ti = self._code(s, n_per_class, rng)
            x = a[:, None] * self.mu[ti, :, s]
            x += rng.standard_normal((n_per_class, self.L.shape[1])) @ self.L.T
            if self.blinks is not None:
                bw = self._blinks(n_per_class, rng)
                x += (bw[:, :, None] * self.topo).reshape(n_per_class, -1)
            X.append(x)
            y.append(np.full(n_per_class, s))
        return np.concatenate(X), np.concatenate(y)

    # ------------------------------------------------------------ scoring
    def moments(self):
        """Exact class means (2, D) and pooled covariance (D, D)."""
        cn = self.cn
        q, s2 = 1 - cn.lapse, 1 + cn.cv ** 2
        means, cov = [], self.cov_g.copy()
        for s in (0, 1):
            M = self.mu[:, :, s]
            mean = q * self.p_tau @ M
            cov += 0.5 * (q * s2 * (M.T * self.p_tau) @ M
                          - np.outer(mean, mean))
            means.append(mean)
        if self.blinks is not None:
            b = self.blinks
            e_a2 = b.amp_uV ** 2 * np.exp(2 * b.amp_sd_log ** 2)
            Ww = self.n_blink * e_a2 * (self.W.T @ self.W) / len(self.W)
            cov += np.kron(Ww, np.outer(self.topo, self.topo))
        return np.array(means), cov

    def asymptote(self):
        """(w, b) of LDA with unlimited training data."""
        means, cov = self.moments()
        lam, V = np.linalg.eigh(0.5 * (cov + cov.T))
        keep = lam > lam.max() * 1e-12
        w = V[:, keep] @ ((V[:, keep].T @ (means[1] - means[0])) / lam[keep])
        return w, -w @ means.sum(0) / 2

    def accuracy_d2(self, w, b, n_draw=20000, seed=0):
        """Signed accuracy-equivalent d'^2, sign * (2 Phi^-1(acc))^2
        (negative below chance), of the rule  w.x + b > 0 -> class 1.
        Returns (d2, acc)."""
        from scipy.stats import norm
        rng = np.random.default_rng(seed)
        sig = np.sqrt(max(w @ self.cov_g @ w, 1e-300))
        acc = 0.0
        if self.blinks is not None:
            wb = self.W @ (w.reshape(self.n_bins, -1) @ self.topo)
        for s in (0, 1):
            a, ti = self._code(s, n_draw, rng)
            m = b + a * (self.mu[ti, :, s] @ w)
            if self.blinks is not None:
                bk = rng.poisson(self.n_blink, n_draw)
                ev = np.repeat(np.arange(n_draw), bk)
                on = rng.integers(0, self.grid.n_t, len(ev))
                amp = self.blinks.amp_uV * np.exp(
                    self.blinks.amp_sd_log * rng.standard_normal(len(ev)))
                np.add.at(m, ev, amp * wb[on])
            acc += 0.5 * norm.cdf((2 * s - 1) * m / sig).mean()
        z = 2 * norm.ppf(acc)
        return float(np.sign(z) * z ** 2), float(acc)
