"""Stage ordering, factor bounds, engines vs brute force, noise vs samples,
calibration (synthetic sphere head, toy kernels)."""
from dataclasses import replace

import numpy as np
import pytest

from ephysbudget.sim import codes
from ephysbudget.sim.arrays import ref_free_basis
from ephysbudget.sim.model import sample_noise
from ephysbudget.sim.noise import corr_matrix
from ephysbudget.decode.budget import budget, attribution
from ephysbudget.decode.observers import (fisher, fisher_source,
                                          fisher_sensor, fisher_spectrum,
                                          recoverable_dims)

LAYOUTS = ["muse", "10-20", "10-10", "n32", "gsn256"]


def test_ref_free_basis():
    for n in (2, 5, 64):
        Q = ref_free_basis(n)
        assert np.allclose(Q.T @ Q, np.eye(n - 1))
        assert np.allclose(Q.T @ np.ones(n), 0)


def test_arrays_are_gsn_subsets(model):
    m = model.eeg.master
    for lay in LAYOUTS:
        a = model.array(lay)
        assert set(a.idx) <= set(m.gsn_idx)
        assert set(a.idx) <= set(model.dense().idx)
    assert model.array("10-20").n_electrodes == 19
    assert model.array("muse").n_electrodes == 5


def test_csd_kernels_independent(model):
    c = model.kernels.csd_condition(model.grid.fs, model.grid.n_t,
                                    model.grid.band)
    assert c.min() > 1e-4


def test_calibration(model):
    """Total brain noise (shot + background) has the target RMS on GSN-256
    (avg ref) in the calibration band."""
    arr = model.array("gsn256")
    comps = model.brain.components(arr)
    bp = model.p.background
    v = sum(model.grid.band_variance(c.psd, bp.calib_band_hz)
            * np.trace(c.C) for c in comps) / arr.n_electrodes
    assert np.sqrt(v) == pytest.approx(bp.target_rms_uV, rel=1e-6)


def test_identical_alternatives_zero(model):
    w = codes.patch(model.anat, model.anat.roi_center(), 10.0)
    c = codes.Code(np.vstack([w, w]), params=model.p.code)
    b = budget(model, c, stages=["neur", "dip", "bg", "chan", "noise"])
    for s in b.stages:
        assert abs(b.d2(s)) < 1e-9 * max(1.0, b.d2("neur") if s != "neur" else 1)


def test_dpi_ordering_and_alphas(model_wide, pair):
    """Data-processing inequality for every stage except body; every α in
    [0, 1] except α_body; the budget telescopes."""
    b = budget(model_wide, pair)
    s = ["neur", "dip", "bg", "proj", "chan", "noise"]
    d = [b.d2(x) for x in s]
    assert all(d[i + 1] <= d[i] * (1 + 1e-6) for i in range(len(d) - 1)), d
    assert b.d2("ceil") <= b.d2("body") * (1 + 1e-9)
    for k, a in b.alphas().items():
        if k != "body":
            assert 0 <= a <= 1 + 1e-6, (k, a)
    prod = np.prod(list(b.alphas().values()))
    assert prod == pytest.approx(b.d2("ceil") / b.d2("neur"), rel=1e-9)


def test_alpha_chan_exact(model_wide, pair):
    proj = fisher(model_wide.problem("proj", pair))[0, 0]
    for lay in LAYOUTS:
        chan = fisher(model_wide.problem("chan", pair, lay))[0, 0]
        assert chan <= proj * (1 + 1e-6), lay
    # more electrodes never hurt (nested farthest-point subsets)
    ds = [fisher(model_wide.problem("chan", pair, f"n{k}"))[0, 0]
          for k in (16, 32, 64, 128)]
    assert all(np.diff(ds) >= -1e-9 * ds[-1])


def test_alpha_dip_analytic(model):
    """Single population, flat-ish patch, no background: α_dip =
    frac * Σ a w^2 / Σ a w * (jittered / sharp spectral energy)."""
    c = codes.patch_vs_null(model.anat, 12.0, params=model.p.code)
    F_M = fisher(model.problem("neur", c))[0, 0]
    F_dip = fisher(model.problem("dip", c))[0, 0]
    w = c.patterns[1]
    a = model.anat.area
    S, S_pop = c.spectra(model.grid)
    wk = model.grid.weights
    smear = (wk * np.abs(S_pop) ** 2).sum() / (wk * np.abs(S) ** 2).sum()
    frac = c.params.participating_fraction["E"]
    expect = frac * (a * w ** 2).sum() / (a * w).sum() * smear
    assert F_dip / F_M == pytest.approx(expect, rel=1e-9)


def test_source_engine_matches_bruteforce(model, pair):
    prob = model.problem("bg", pair)
    nz = prob.noise
    bins = [2, 9, 40]
    w = np.zeros_like(prob.weights)
    w[bins] = prob.weights[bins]
    prob = replace(prob, weights=w)
    F_eng = fisher_source(prob)[0, 0]
    pos, hemi = model.anat.pos[nz.idx], model.anat.hemi[nz.idx]
    bp = model.p.background
    Cs = corr_matrix(pos, pos, hemi, hemi, bp.length_mm, bp.interhemispheric)
    n_pop, n_v = nz.nX.shape
    U = np.zeros((n_pop * n_v, n_v))
    for X in range(n_pop):
        U[X * n_v:(X + 1) * n_v] = np.diag(nz.nX[X])
    t = prob.terms[0]
    F = 0.0
    for k in bins:
        Sig = np.diag(nz.nX.ravel()) + nz.psd_q[k] * U @ Cs @ U.T
        D = (np.outer(t.g, prob.area * t.W[0]) * t.U[k]).ravel()
        F += w[k] * np.real(np.conj(D) @ np.linalg.solve(Sig, D))
    assert F_eng == pytest.approx(F, rel=1e-6)


def test_sensor_engine_consistent(model, pair):
    prob = model.problem("noise", pair)
    F = fisher_sensor(prob)[0, 0]
    assert F == pytest.approx(fisher_spectrum(prob).sum(), rel=1e-8)


def test_noise_covariance_matches_samples(model, pair, rng):
    prob = model.problem("body", pair, "10-20")
    x = sample_noise(prob.noise, model.grid, 1500, rng)
    C_emp = np.einsum("nit,njt->ij", x, x) / (x.shape[0] * x.shape[2])
    C = prob.noise.band_cov(model.grid)
    assert np.linalg.norm(C_emp - C) / np.linalg.norm(C) < 0.03


def test_sampled_means_match(model, pair):
    """Sampled per-alternative means converge to the analytic means."""
    d2 = fisher(model.problem("noise", pair, "10-20"))[0, 0]
    code = pair.with_(delta_rate=pair.params.delta_rate * np.sqrt(2e4 / d2))
    X, y, prob = model.sample(code, 200, "noise", "10-20", seed=3)
    G, s = model.sensor_terms(code, prob.array, contrasts=False)[0]
    for a in range(2):
        ref = np.fft.irfft(np.outer(G[:, a], s * model.grid.band),
                           n=model.grid.n_t)
        mu = X[y == a].mean(0)
        assert np.linalg.norm(mu - ref) / np.linalg.norm(ref) < 0.1


def test_ideal_observer_on_samples(model, pair):
    """Apply the analytic Hotelling weights (per bin) to sampled events: the
    empirical d'^2 of the score equals the analytic d'^2."""
    prob = model.problem("noise", pair, "10-20")
    # scale the code so d'^2 is moderate
    d2 = fisher(prob)[0, 0]
    code = pair.with_(delta_rate=pair.params.delta_rate * np.sqrt(4 / d2))
    prob = model.problem("noise", code, "10-20")
    d2 = fisher(prob)[0, 0]
    X, y, _ = model.sample(code, 1500, "noise", "10-20", seed=5)
    Xf = np.fft.rfft(X, axis=-1)
    G, s = prob.terms[0]
    from ephysbudget.decode.observers import _bin_covs
    bins = np.flatnonzero(prob.weights > 0)
    Sig = _bin_covs(prob.noise, bins)
    rhs = np.broadcast_to(G[:, 0], (len(bins), G.shape[0]))[..., None]
    W = np.linalg.solve(Sig, rhs)[..., 0] * s[bins, None]     # (nb, d)
    score = np.real(np.einsum("b,bd,ndb->n", prob.weights[bins],
                              np.conj(W), Xf[..., bins]))
    m0, m1 = score[y == 0].mean(), score[y == 1].mean()
    v = 0.5 * (score[y == 0].var() + score[y == 1].var())
    assert (m1 - m0) ** 2 / v == pytest.approx(d2, rel=0.1)


def test_shot_noise_matches_spike_trains(model, rng):
    """Campbell: kernel-filtered Poisson counts have PSD n r dt |P(f)|^2."""
    g = model.grid
    n_neur, r = 2000, 5.0
    lam = n_neur * r * g.dt
    counts = rng.poisson(lam, size=(300, g.n_t)) - lam
    h = model.kernels.dipole_fir(g.fs)["E"]
    P = np.fft.rfft(h, n=g.n_t)
    Xf = np.fft.rfft(counts, axis=-1) * P
    psd_emp = (np.abs(Xf) ** 2).mean(0) / g.n_t
    psd = lam * np.abs(P) ** 2
    band = g.band & (psd > psd.max() * 1e-6)
    assert np.mean(psd_emp[band] / psd[band]) == pytest.approx(1.0,
                                                               abs=0.02)


def test_cleaning_and_body(model, pair):
    """Cleaning never increases Ceil; α_body <= 1 without body signal and
    can exceed 1 with a code-related body signal."""
    b = budget(model, pair)
    assert b.alpha("clean") <= 1 + 1e-9
    assert b.alpha("body") <= 1 + 1e-9
    cb = pair.with_body(blink=[0.0, 3.0], emg_temporalis_l=[0.0, 1.0])
    b2 = budget(model, cb)
    assert b2.alpha("body") > 1
    assert b2.alpha("clean") <= 1 + 1e-9
    assert 0 < b2.info["neural_share"] < 1
    # nested cleaning: removing more components loses more
    m2 = model.with_(body=dict(cleaning=("blink",)))
    c1 = fisher(m2.problem("ceil", cb))[0, 0]
    c_all = fisher(model.problem("ceil", cb))[0, 0]
    assert c_all <= c1 * (1 + 1e-9)


def test_monotonic_in_noise(model, pair):
    ds = [fisher(model.with_(background=dict(scale=s)).problem("chan",
                                                              pair))[0, 0]
          for s in (0.1, 1.0, 10.0)]
    assert ds[0] > ds[1] > ds[2]
    ds = [fisher(model.with_(instrument=dict(scale=s)).problem("noise",
                                                              pair))[0, 0]
          for s in (0.1, 1.0, 10.0)]
    assert ds[0] > ds[1] > ds[2]


def test_shapley_sums_to_total(model, pair):
    res = attribution(model, pair)
    assert sum(res["shares"].values()) == pytest.approx(res["total"],
                                                        rel=1e-9)
    assert res["ceil_ideal"] >= res["ceil_real"]


def test_dense_convergence_in_truncation(model, pair):
    p1 = fisher(model.problem("proj", pair))[0, 0]
    m2 = model.with_(sim=dict(dense_tol=1e-6))
    p2 = fisher(m2.problem("proj", pair))[0, 0]
    assert m2.dense().d >= model.dense().d
    assert p1 == pytest.approx(p2, rel=0.01)


def test_latent_dims_bounded(model):
    c = codes.latent_patches(model.anat, 12, params=model.p.code)
    b = budget(model.with_(background=dict(scale=1e-3),
                           instrument=dict(scale=1e-3)), c,
               arr="10-20", stages=["neur", "dip", "chan"])
    assert b.dims("neur") == 12
    assert b.dims("chan") <= model.array("10-20").d
    ev, k = recoverable_dims(b.F["chan"], c.prior_cov)
    assert k == b.dims("chan")
    assert b.bits("chan") <= b.bits("neur")


def test_multiclass(model):
    roi = model.anat.roi_idx
    c = codes.patch_set(model.anat, roi[[0, len(roi) // 2, -1]], 8.0,
                        params=model.p.code)
    b = budget(model, c, stages=["neur", "chan", "noise"])
    P = b.pairwise("noise")
    assert P.shape == (3, 3) and np.allclose(P, P.T)
    assert 0 < b.bits("noise") <= np.log2(3)


def test_recorded_spikes_below_neural_information(model, pair):
    """MUA units are a pooled subset of the coding neurons, so their d'^2
    is below ℑ."""
    from ephysbudget.decode import spikes
    neur = fisher(model.problem("neur", pair))[0, 0]
    sites = [model.anat.pos[pair.support()]]
    units = spikes.mua_units(model, pair, sites, n_units=1000, n_mua=5)
    d2 = spikes.fisher_mua(model, pair, units)
    assert 0 < d2 < neur
    assert np.all(units[:, 1:] <= 5) and np.all(units[:, 0] > 0)


def test_continuous_recording_matches_sample(model, pair):
    """A continuous recording (one event per epoch, noise without seams)
    has the per-event statistics of Model.sample, resampled to 256 Hz:
    class means and the noise variance of window means."""
    from scipy.signal import resample
    from ephysbudget.decode import superres
    arr = model.array(model.p.array.layout)
    d2 = fisher(model.problem("noise", pair, arr))[0, 0]
    pair = pair.with_(delta_rate=pair.params.delta_rate * np.sqrt(1e3 / d2))
    labels = np.tile([0, 1], 200)
    V = superres.continuous_recording(model, pair, arr, labels, seed=1)
    n = int(superres.ZUNA_FS)
    E = V.reshape(V.shape[0], len(labels), n).transpose(1, 0, 2)
    X, y, prob = model.sample(pair, 200, stage="noise", arr=arr, seed=2)
    B = np.eye(prob.array.d) if prob.basis is None else prob.basis
    S = resample(np.einsum("cd,ndt->nct", prob.array.basis, np.einsum(
        "de,net->ndt", B, X)), n, axis=-1)
    win = slice(n // 3, 2 * n // 3)
    mc, ms = E[:, :, win].mean(-1), S[:, :, win].mean(-1)
    # noise variance of window means (pooled over channels)
    vc = np.mean([mc[labels == k].var(0).mean() for k in (0, 1)])
    vs = np.mean([ms[y == k].var(0).mean() for k in (0, 1)])
    assert 0.8 < vc / vs < 1.25
    dc = mc[labels == 0].mean(0) - mc[labels == 1].mean(0)
    ds = ms[y == 0].mean(0) - ms[y == 1].mean(0)
    assert np.corrcoef(dc, ds)[0, 1] > 0.95
    assert 0.8 < np.linalg.norm(dc) / np.linalg.norm(ds) < 1.25


def _three_alt(pair):
    """The pair as alternatives 1, 2 against no code (alternative 0)."""
    from ephysbudget.sim.codes import Code
    P = pair.patterns
    return Code(np.vstack([np.zeros_like(P[0]), P]), "discrete", pair.params)


def test_bin_grams_sum_to_fisher(model, pair):
    from ephysbudget.decode import spikes
    from ephysbudget.decode.observers import bin_grams
    c = np.array([1.0, -1.0])
    G, _ = bin_grams(model.problem("noise", _three_alt(pair), "10-10"))
    assert np.isclose(c @ np.real(G.sum(0)) @ c,
                      fisher(model.problem("noise", pair, "10-10"))[0, 0])
    sites = [model.anat.pos[pair.patterns[0].argmax()][None]]
    u2 = spikes.mua_units(model, pair, sites, n_units=200, n_mua=5)
    u3 = spikes.mua_units(model, _three_alt(pair), sites, n_units=200,
                          n_mua=5)
    G, _ = spikes.mua_bin_grams(model, _three_alt(pair), u3)
    assert np.isclose(c @ np.real(G.sum(0)) @ c,
                      spikes.fisher_mua(model, pair, u2))


def test_cognitive_noise(model, pair):
    """No cognitive noise: linear Fisher = Fisher and the Monte Carlo ideal
    observer matches Phi(d'/2); lapses cap the accuracy at 1 - p/2; the
    ideal observer is never below the linear decoder."""
    from ephysbudget.decode import cognitive as cg
    from ephysbudget.decode.observers import bin_grams
    G, b = bin_grams(model.problem("noise", _three_alt(pair), "10-10"))
    G = G / (np.array([1, -1]) @ np.real(G.sum(0)) @ np.array([1, -1]))
    f = model.grid.f[b]
    G, f = cg.trim_bins(G, f)                      # now d'^2 = 1
    none = cg.CognitiveNoise()
    assert np.isclose(cg.linear_fisher(G, f, none), 1.0)
    r = cg.accuracy_d2(G, f, none, n_mc=200_000)
    assert abs(r["ideal"] - 1.0) < 0.03 and abs(r["linear"] - 1.0) < 0.03
    big = cg.accuracy_d2(1e4 * G, f, cg.CognitiveNoise(lapse=0.1),
                         n_mc=20_000)
    assert np.isclose(big["err_ideal"], 0.05, atol=1e-3)
    r = cg.accuracy_d2(30 * G, f, cg.CognitiveNoise.at(1.0), n_mc=50_000)
    assert r["ideal"] >= r["linear"] * 0.98
    assert cg.linear_fisher(G, f, cg.CognitiveNoise.at(0.5)) < 1.0


def test_feature_sim(model, pair):
    """Feature-space simulator: tau = 0 means equal feature_moments; the
    unlimited-data LDA of Gaussian features reaches fisher_features; the
    sampled moments (blinks + cognitive noise) match the exact ones; the
    semi-analytic accuracy matches the empirical one."""
    from ephysbudget.decode import cognitive as cg, decoders as dc
    from ephysbudget.decode.observers import feature_moments, fisher_features
    g = model.grid
    prob = model.problem("noise", _three_alt(pair), "10-20")
    c = np.array([1.0, -1.0])
    mu, _ = feature_moments(prob, 10, g)
    assert np.allclose(dc.feature_means(prob, 10, g)[0], mu)
    fs = dc.FeatureSim(prob, g, 10)
    w, b = fs.asymptote()
    assert np.isclose(fs.accuracy_d2(w, b)[0],
                      c @ fisher_features(prob, 10, g) @ c, rtol=1e-6)
    topo = model.body.T(prob.array, ["blink"])[:, 0]
    fs = dc.FeatureSim(prob, g, 10,
                       cn=cg.CognitiveNoise.at(0.5), blinks=dc.Blinks(),
                       blink_topo=topo)
    X, y = fs.sample(40_000, np.random.default_rng(0))
    _, C = fs.moments()
    Ce = 0.5 * (np.cov(X[y == 0].T) + np.cov(X[y == 1].T))
    assert np.abs(Ce - C).max() < 0.03 * np.abs(C).max()
    w, b = fs.asymptote()
    acc = fs.accuracy_d2(w, b)[1]
    assert abs(((X @ w + b > 0) == y).mean() - acc) < 0.01
