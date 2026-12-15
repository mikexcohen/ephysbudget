"""Plotting helpers (matplotlib only; headless-friendly).

Colours follow Framework.svg: purple = physics (H1), teal = noise (H2,
H3), gray = code, body, processing, decoder. Every swept parameter should
be labelled with its tag and factor (params.label).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from .framework import FACTORS, FACTOR_COLORS, STAGES, STAGE_LABEL, to_db
from .params import repo_path


def _ax(ax, **kw):
    if ax is None:
        _, ax = plt.subplots(**kw)
    return ax


def savefig(fig, analysis, head, name):
    """figures/<analysis>/<head>/<name>.png (in the repository root)"""
    d = repo_path("figures") / analysis / head
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=130, bbox_inches="tight")
    return d / f"{name}.png"


# ---------------------------------------------------------------------------
def plot_budget(b, ax=None, title=None):
    """αs of a pair budget in dB (bars), coloured by tag."""
    ax = _ax(ax, figsize=(6, 3))
    al = b.alphas()
    keys = list(al)
    vals = [to_db(al[k]) for k in keys]
    ax.bar(range(len(keys)), vals, color=[FACTOR_COLORS[k] for k in keys])
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([FACTORS[k].name for k in keys])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("α (dB)")
    ax.set_title(title or f"{b.code.get('label', '')}: Ceil = "
                 f"{b.d2('ceil'):.3g} d'²/event, "
                 f"{b.bits_per_s('ceil'):.3g} bits/s", fontsize=9)
    return ax


def plot_stages(b, ax=None, label=None, **kw):
    """d'^2 per event across stages (log scale)."""
    ax = _ax(ax, figsize=(6, 3))
    st = b.stages
    ax.semilogy(range(len(st)), [b.d2(s) for s in st], "o-", label=label,
                **kw)
    ax.set_xticks(range(len(st)))
    ax.set_xticklabels([STAGE_LABEL.get(s, s) for s in st])
    ax.set_ylabel("d'² per event")
    return ax


def plot_kernels(kernels, fs=None, ax=None):
    """Per-spike dipole kernels (fine grid; resampled if fs given)."""
    ax = _ax(ax, figsize=(5, 3))
    for X, h in kernels.dipole.items():
        t = np.arange(1, len(h) + 1) * kernels.dt_ms
        ax.plot(t, h, label=f"pre {X}")
        if fs:
            hc = kernels.dipole_fir(fs)[X] * 1e6
            ax.plot((np.arange(len(hc)) - 0.5) * 1000 / fs, hc, "o", ms=3,
                    color=ax.lines[-1].get_color())
    ax.set(xlabel="lag (ms)", ylabel="dipole per spike (nA·µm)")
    ax.legend(frameon=False)
    return ax


def plot_csd_kernels(kernels, fs=1000.0, axes=None):
    """Laminar CSD kernels (depth x lag) per presynaptic population."""
    pops = kernels.populations
    if axes is None:
        _, axes = plt.subplots(1, len(pops), figsize=(4 * len(pops), 3))
    z = 0.5 * (kernels.z_edges[:-1] + kernels.z_edges[1:])
    for ax, X in zip(np.atleast_1d(axes), pops):
        h = kernels.csd_fir(fs)[X]
        v = np.abs(h).max()
        ax.imshow(h, aspect="auto", origin="lower", cmap="RdBu_r",
                  vmin=-v, vmax=v,
                  extent=[0, h.shape[1] * 1000 / fs, z[0], z[-1]])
        ax.set(title=f"pre {X}", xlabel="lag (ms)", ylabel="depth (µm)")
    return axes


def plot_cortex(anat, values=None, view="lateral-left", ax=None, cmap="viridis",
                s=4, vmin=None, vmax=None, roi_outline=True):
    """2D projection of the source space (painter's algorithm)."""
    ax = _ax(ax, figsize=(5, 4))
    pos = anat.pos
    if view == "lateral-left":
        sel, xy, depth = anat.hemi == 0, pos[:, [1, 2]] * [-1, 1], -pos[:, 0]
    elif view == "lateral-right":
        sel, xy, depth = anat.hemi == 1, pos[:, [1, 2]], pos[:, 0]
    elif view == "top":
        sel, xy, depth = np.ones(anat.n, bool), pos[:, [0, 1]], pos[:, 2]
    else:
        raise ValueError(view)
    v = np.zeros(anat.n) if values is None else np.asarray(values)
    o = np.flatnonzero(sel)[np.argsort(depth[sel])]
    sc = ax.scatter(xy[o, 0], xy[o, 1], c=v[o], s=s, cmap=cmap, vmin=vmin,
                    vmax=vmax, linewidths=0)
    if roi_outline:
        r = o[anat.roi[o]]
        ax.scatter(xy[r, 0], xy[r, 1], s=s * 0.3, c="k", alpha=0.15,
                   linewidths=0)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax, sc


def plot_topo(model, arr, values, ax=None, **kw):
    """Topomap of channel values (average reference) on an array."""
    import mne
    ax = _ax(ax, figsize=(3.5, 3.5))
    m = model.eeg.master
    names = [m.names[i] for i in arr.idx]
    info = mne.create_info(names, 1000.0, "eeg")
    info.set_montage(mne.channels.make_dig_montage(
        ch_pos={n: m.pos[i] * 1e-3 for n, i in zip(names, arr.idx)},
        coord_frame="head"))
    im, _ = mne.viz.plot_topomap(np.asarray(values), info, axes=ax,
                                 show=False, **kw)
    return ax, im


def plot_learning_curve(lc, ax=None, label=None):
    ax = _ax(ax, figsize=(5, 3.5))
    ax.loglog(lc["seconds"], lc["d2_emp"].clip(1e-6), "o-",
              label=label or lc["decoder"])
    ax.axhline(lc["d2_features"], ls="--", c="gray",
               label="feature-restricted ideal")
    ax.axhline(lc["d2_ceil"], ls=":", c="k", label="Ceil (ideal)")
    rp = lc.get("raudys_pikelis")
    if rp is not None and np.isfinite(rp).any():
        ax.loglog(lc["seconds"], rp, "x", c="gray", label="Raudys-Pikelis")
    ax.set(xlabel="training data (s)", ylabel="d'² per event")
    ax.legend(frameon=False, fontsize=8)
    return ax


__all__ = ["plot_budget", "plot_stages", "plot_kernels", "plot_csd_kernels",
           "plot_cortex", "plot_topo", "plot_learning_curve", "savefig",
           "STAGES"]
