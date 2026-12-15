"""Recorded spikes: multi-unit activity (MUA) at electrode contacts.   [CODE]

ℑ (stage ``neur``) is the information in *all* coding neurons. Nobody
records millions of neurons, so the papers compare the field modalities
with an optimistic spike recording instead: ``n_units`` multi-unit sites
(e.g. 1000, a 1024-channel array) spread over the contacts of one or more
arrays, each pooling ``n_mua`` neurons of the nearest cortical vertex (E/I
drawn by density). A neuron codes as in the model (``Code``): population X
with probability participating_fraction[X] x pattern weight, nested between
the alternatives. Spiking is Poisson at baseline plus the code; there is no
background modulation and no spike-sorting error.

* ``mua_units``: draw the units -> (n_units, 1 + n_alt) array: summed
  baseline rate (spikes/s) and coding-neuron count per alternative.
* ``fisher_mua``: d'^2 per event of a pair, band Fisher information (the
  same convention as ``Code.fisher_neural``).
* ``time_to_pc``: exact ideal observer (Poisson likelihood ratio, Monte
  Carlo) in a window centred on the response peak: the shortest window that
  reaches a target accuracy; plus the Gaussian approximation.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def mua_units(model, code, sites, n_units=1000, n_mua=5, seed=3):
    """Units spread evenly over the sites (one (n_contacts, 3) position
    array per electrode array, cycling through the contacts); each unit's
    neurons belong to the vertex nearest its contact."""
    a, k = model.anat, model.kernels
    pops = k.populations
    dens = np.array([k.density[X] for X in pops])
    rate = np.array([k.rate[X] for X in pops])
    pf = np.array([code.params.participating_fraction.get(X, 0.0)
                   for X in pops])
    tree = cKDTree(a.pos)
    rng = np.random.default_rng(seed)
    units = []
    for pos in sites:
        v = tree.query(np.atleast_2d(pos))[1]
        for i in range(n_units // len(sites)):
            vi = v[i % len(v)]
            X = rng.choice(len(pops), n_mua, p=dens / dens.sum())
            q = rng.random(n_mua)
            units.append([rate[X].sum()] +
                         [int((q < pf[X] * w[vi]).sum())
                          for w in code.patterns])
    return np.array(units, float)


def fisher_mua(model, code, units):
    """d'^2 per event (pairs: alternatives 0 and 1), band Fisher."""
    g = model.grid
    S, _ = code.spectra(g)
    per_neuron = (g.weights * np.abs(code.params.delta_rate * g.dt * S)
                  ** 2).sum()
    return float(((units[:, 1] - units[:, 2]) ** 2
                  / (units[:, 0] * g.dt)).sum() * per_neuron)


def mua_bin_grams(model, code, units):
    """Per-bin Gram matrices of the alternatives' templates (each against
    no code; alternatives 1..n_alt-1 of a code whose alternative 0 is no
    code), as observers.bin_grams: (Γ (nb, K, K), bin indices)."""
    g = model.grid
    S, _ = code.spectra(g)
    bins = np.flatnonzero(g.weights > 0)
    spec = g.weights[bins] * np.abs(code.params.delta_rate * g.dt
                                    * S[bins]) ** 2
    N = units[:, 2:] - units[:, [1]]                 # (n_units, K)
    M = (N / (units[:, [0]] * g.dt)).T @ N
    return spec[:, None, None] * M[None].astype(complex), bins


def time_to_pc(code, units, pc_target, T_grid=None, dt=0.5e-3, n_mc=40000,
               seed=0):
    """Shortest window (s), centred on the response peak, in which the
    exact Poisson ideal observer reaches accuracy pc_target (pairs).

    Returns dict(t=..., t_gauss=..., T_grid=..., pc_grid=...); t_gauss is
    the window where the Gaussian (Fisher) approximation reaches the same
    d'. Informative units are grouped by type for speed."""
    cp = code.params
    dr = cp.delta_rate
    T_grid = np.geomspace(5e-4, 0.1, 40) if T_grid is None else T_grid
    inf = units[units[:, 1] != units[:, 2]]
    types, n_type = np.unique(inf, axis=0, return_counts=True)

    def bump(t):
        return np.exp(-0.5 * ((t - cp.profile_center_s) / cp.profile_sd_s)
                      ** 2)

    def pc(T):
        nbin = max(1, int(np.ceil(T / dt)))
        tb = cp.profile_center_s + (np.arange(nbin) + 0.5) / nbin * T - T / 2
        lam = [n_type[:, None] * (types[:, :1] + dr * types[:, 1 + k, None]
                                  * bump(tb)[None]) * T / nbin
               for k in (0, 1)]
        wlog = np.log(lam[0] / lam[1]).ravel()
        off = (lam[0] - lam[1]).sum()
        rng = np.random.default_rng(seed)
        out = 0.0
        for k, sign in ((0, 1), (1, -1)):
            n = rng.poisson(lam[k].ravel(), size=(n_mc, wlog.size))
            llr = sign * (n @ wlog - off)
            out += 0.5 * ((llr > 1e-12).mean()
                          + 0.5 * (np.abs(llr) <= 1e-12).mean())
        return out

    pc_grid = np.array([pc(T) for T in T_grid])
    i = int(np.argmax(pc_grid >= pc_target))
    if not (i > 0 and pc_grid[i] >= pc_target):
        raise ValueError("target accuracy not bracketed by T_grid")
    t = float(np.exp(np.interp(pc_target, pc_grid[i - 1:i + 1],
                               np.log(T_grid[i - 1:i + 1]))))
    # Gaussian approximation in the same window
    from scipy.stats import norm
    d2_target = (2 * norm.ppf(pc_target)) ** 2
    fis_rate = (dr ** 2 * (inf[:, 1] - inf[:, 2]) ** 2 / inf[:, 0]).sum()
    tt = np.linspace(-0.2, 0.2, 40001)
    cum = np.array([fis_rate * np.trapezoid(
        bump(cp.profile_center_s + tt[np.abs(tt) <= T / 2]) ** 2,
        tt[np.abs(tt) <= T / 2]) for T in T_grid])
    t_gauss = float(np.exp(np.interp(d2_target, cum, np.log(T_grid))))
    return dict(t=t, t_gauss=t_gauss, T_grid=T_grid, pc_grid=pc_grid)
