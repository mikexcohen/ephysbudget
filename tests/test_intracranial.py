"""ECoG / LFP branches (sim/intracranial.py) on the synthetic sphere head
with toy kernels: disc potentials, mode tables, stage ordering, exact
α_chan, the complex-noise Fisher engine, sampler, feature moments and
the windowed observer."""
import numpy as np
import pytest

from ephysbudget.decode.observers import (feature_moments, fisher,
                                          fisher_windows)
from ephysbudget.sim import intracranial as ic
from ephysbudget.sim.arrays import Array
from ephysbudget.sim.model import sample_noise

SMALL = dict(ecog_shape=(3, 3), ecog_pitch_mm=4.0, utah_side=4,
             dense_ecog_pitch_mm=3.0, dense_ecog_margin_mm=2.0,
             dense_lfp_pitch_mm=0.6, dense_lfp_margin_mm=0.3,
             dense_lfp_depths_mm=(0.0,), quad_min_mm=0.08)


@pytest.fixture(scope="module")
def branches(model_wide, pair):
    m = model_wide.with_(intracranial=SMALL)
    ip = m.p.intracranial
    ca, cb = pair.meta["centers"]
    cache = m.p.sim.cache_dir
    me = m.intracranial("ecog", ic.ecog_grid(m.anat, ca, ip, cache_dir=cache))
    ml = m.intracranial("lfp", [ic.utah_array(m.anat, ca, ip, "uA", cache),
                                ic.utah_array(m.anat, cb, ip, "uB", cache)])
    return dict(ecog=me, lfp=ml)


def test_disc_potential():
    t = np.array([0.0, 0.3, 1.0, 4.0])
    F = ic._disc_F([0.0], t)[0]
    np.testing.assert_allclose(F, 2 * (np.sqrt(1 + t ** 2) - t), rtol=1e-6)
    # far field -> 1/r; continuous across the disc edge
    assert abs(ic._disc_F([9.0], [7.0])[0, 0] * np.hypot(9, 7) - 1) < 2e-3
    e = ic._disc_F([0.999, 1.001], [0.05])[:, 0]
    assert abs(e[0] - e[1]) < 1e-2 * e.mean()
    # interpolated table agrees with direct evaluation
    v = ic.disc_potential(np.array([0.13]), np.array([0.07]), 0.15)
    ref = ic._disc_F([0.13 / 0.15], [0.07 / 0.15])[0, 0] / 0.15
    assert abs(v[0] / ref - 1) < 1e-3


def test_current_conserved(model):
    I = model.kernels.current_tf(model.grid.fs, model.grid.n_t)
    assert np.abs(I.sum(1)).max() < 1e-12 * np.abs(I).max()


def test_mode_table_far_field(model):
    modes = ic.DepthModes(model.kernels, model.grid)
    tab = ic._ModeTable(modes, 0.3)
    rho, H = np.array([6.0, 9.5]), np.array([3.0, -8.0])
    r = np.sqrt(rho[:, None] ** 2 + (H[:, None] - modes.z_mm) ** 2)
    exact = (modes.u @ (1 / r).T) / (4 * np.pi * 0.3)
    np.testing.assert_allclose(tab(rho, H), exact, rtol=2e-3,
                               atol=1e-3 * np.abs(exact).max())


@pytest.mark.parametrize("mod", ["ecog", "lfp"])
def test_stage_ordering_and_exact_chan(branches, pair, mod):
    m = branches[mod]
    assert m.stages()[-1] == "ceil" and "body" not in m.stages()
    d2 = {s: fisher(m.problem(s, pair))[0, 0] for s in m.stages()}
    st = list(d2)
    for a, b in zip(st[:-1], st[1:]):
        assert d2[b] <= d2[a] * (1 + 1e-6), (a, b, d2)
    assert d2["ceil"] == pytest.approx(d2["noise"])
    # the actual contacts inside the dense forward give the same chan
    arr = m.array()
    sub = Array("sub", arr.idx, arr.labels, basis=np.eye(len(arr.idx)),
                info=dict(fwd="dense"))
    assert fisher(m.problem("chan", pair, sub))[0, 0] == \
        pytest.approx(d2["chan"], rel=1e-5)


@pytest.mark.parametrize("mod", ["ecog", "lfp"])
def test_complex_engine_bruteforce(branches, pair, mod):
    m = branches[mod]
    prob = m.problem("noise", pair)
    assert prob.noise.is_complex
    G = np.concatenate([G for G, _ in prob.terms], 1)
    S = np.stack([s for _, s in prob.terms])
    tot = 0.0
    for k in np.flatnonzero(prob.weights > 0)[::7]:
        r = G @ S[:, k]
        P = prob.noise.cov(k)
        assert np.abs(P - P.conj().T).max() <= 1e-10 * np.abs(P).max()
        big = 0.5 * np.block([[P.real, -P.imag], [P.imag, P.real]])
        rr = np.r_[r.real, r.imag]
        tot += prob.weights[k] * 0.5 * rr @ np.linalg.solve(big, rr)
    sub = prob.weights.copy()
    keep = np.zeros_like(sub, bool)
    keep[np.flatnonzero(prob.weights > 0)[::7]] = True
    prob.weights = np.where(keep, sub, 0.0)
    assert fisher(prob)[0, 0] == pytest.approx(tot, rel=1e-8)


def test_complex_sampler_and_features(branches, pair, rng):
    m = branches["ecog"]
    prob = m.problem("noise", pair)
    X = sample_noise(prob.noise, m.grid, 4000, rng)
    C = np.einsum("ndt,net->de", X, X) / X.shape[0] / X.shape[2]
    Ca = prob.noise.band_cov(m.grid)
    assert np.linalg.norm(C - Ca) / np.linalg.norm(Ca) < 0.03
    # window-mean feature covariance (2 windows)
    _, cov = feature_moments(prob, 2, m.grid)
    h = m.grid.n_t // 2
    Fs = np.concatenate([X[..., :h].mean(-1), X[..., h:].mean(-1)], 1)
    emp = np.cov(Fs.T)
    assert np.linalg.norm(emp - cov) / np.linalg.norm(cov) < 0.05


def test_window_observer_full_window(branches, pair):
    """Unbinned full window with the mean removed = the frequency-domain
    observer (the band drops only DC)."""
    m = branches["ecog"]
    prob = m.problem("noise", pair)
    assert m.grid.band_hz[1] is None and m.grid.band_hz[0] <= \
        m.grid.fs / m.grid.n_t
    D, nb = fisher_windows(prob, m.grid, bin_s=1 / m.grid.fs,
                           max_s=m.grid.n_t / m.grid.fs)
    assert nb[-1] == m.grid.n_t
    np.testing.assert_allclose(D[-1], fisher(prob)[0, 0], rtol=1e-6)


def test_window_observer_bruteforce(branches, pair):
    """Short binned windows against a direct time-domain construction."""
    m = branches["lfp"]
    g = m.grid
    prob = m.problem("noise", pair)
    w, n, t0 = 5, 12, 83                      # 5 ms bins, 60 ms, at 415 ms
    D, _ = fisher_windows(prob, g, bin_s=w / g.fs, max_s=n * w / g.fs)
    G = np.concatenate([G for G, _ in prob.terms], 1)
    S = np.stack([s for _, s in prob.terms])
    s = np.fft.irfft(G @ S, n=g.n_t, axis=-1)
    T = n * w
    ts = t0 * w + np.arange(T)
    lag = ts[:, None] - ts[None, :]
    d = G.shape[0]
    C = np.zeros((T, d, T, d))
    for k in range(g.F):
        P = prob.noise.cov(k)
        ph = np.exp(2j * np.pi * k * lag / g.n_t)
        C += g.mult[k] / g.n_t * np.real(ph[:, None, :, None]
                                         * P[None, :, None, :])
    C = C.reshape(T * d, T * d)
    x = s[:, ts].T.reshape(-1)
    Bm = np.kron(np.kron(np.eye(n), np.ones((1, w))), np.eye(d))
    Cb, xb = Bm @ C @ Bm.T, Bm @ x
    U = np.tile(np.eye(d), (n, 1))
    Q = np.linalg.svd(np.eye(n * d) - U @ np.linalg.pinv(U))[0][:, :n * d - d]
    ref = xb @ Q @ np.linalg.solve(Q.T @ Cb @ Q, Q.T @ xb)
    assert D[n - 1, t0] == pytest.approx(ref, rel=1e-6)
    assert np.all(np.diff(D[:, t0]) >= -1e-9 * D[-1, t0])
