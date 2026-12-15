# %% [markdown]
# Decoding information budget paper, Figure 4: extent vs intensity (H1).
#
# One patch vs rest (centre: patch A of Figure 2) for a grid of patch radii
# and fractions of E cells coding. Three panels: spikes (1000 MUA units at
# one Utah array centred on the patch), LFP (that array), EEG 64. Colour:
# log10 d'^2 per event. Two lines through the Figure 2 code (r = 10 mm,
# 10 % of E cells):
#   - a fixed fraction (10 %, dashed): a larger patch recruits more cells
#   - a fixed number of coding cells (solid): p_E(r) = 10 % x (Σ A w at
#     r = 10 mm) / (Σ A w at r), the same 3.1 M cells spread over a larger
#     or smaller patch
# Along the first line information grows with the radius for fields; along
# the second it falls: the cross-over that Figure 3 showed as two curves.
#
# Fields are linear in the code (d'^2 ∝ p_E^2 at a given radius); spikes
# are not (each MUA site pools five neurons), so every cell is computed.
#
# Results cached in cache/figure4/grid.pkl (delete to recompute; ~10 min).
#
# Run from any folder:
#   MPLBACKEND=Agg python papers/decbudget/figure4.py   (from the repository root)
# Output: figures/fig4.pdf (+ png) and figure4_numbers.json, next to this script.

# %%
import json
import pickle
import time

import numpy as np
import matplotlib.pyplot as plt

from ephysbudget import Params
from ephysbudget.params import ROOT
from ephysbudget.decode import spikes
from ephysbudget.decode.observers import fisher
from ephysbudget.sim import codes, intracranial as ic
from ephysbudget.sim.codes import Code
from ephysbudget.sim.model import Model

PAPER = ROOT / "papers" / "decbudget"
FIG_OUT = PAPER / "figures" / "fig4"
NUM_OUT = PAPER / "figure4_numbers.json"
CACHE = ROOT / "cache" / "figure4"

RADIUS, SEP0, P0 = 10.0, 20.0, 0.1   # Figure 2 code
R_GRID = [2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
P_GRID = np.geomspace(0.01, 1.0, 17)  # fraction of E cells coding
N_UNITS, N_MUA = 1000, 5
PANELS = [("spikes", "Spikes (1000 units, 1 Utah)"),
          ("lfp", "LFP (1 Utah)"), ("eeg64", "EEG 64")]

t0 = time.time()
p = Params()
p.sim.n_jobs = 8
m = Model(p)
a = m.anat
taper = m.p.code.taper_mm
cA = ic.exposed_pairs(a, SEP0, n=1, seed=0)[0][0]   # Figure 2 patch A
utah = ic.utah_array(a, cA, m.p.intracranial, name="utahA")
m_lfp = m.intracranial("lfp", [utah])
lfp_arr = m_lfp.array(list(m_lfp.branch.names))


def d2(model, code, arr=None):
    return float(fisher(model.problem("noise", code, arr))[0, 0])


def patch_area(r):
    """Σ A w (mm^2): the patch's area, weighted by its taper."""
    return float((a.area * codes.patch(a, cA, r, taper)).sum())


def run_grid():
    out = {k: np.full((len(P_GRID), len(R_GRID)), np.nan) for k, _ in PANELS}
    for j, r in enumerate(R_GRID):
        w = codes.patch(a, cA, r, taper)
        for i, pE in enumerate(P_GRID):
            code = Code(np.vstack([np.zeros_like(w), w]), "discrete",
                        m.p.code).with_(
                participating_fraction={"E": pE, "I": 0.0})
            units = spikes.mua_units(m, code, [utah.pos], N_UNITS, N_MUA,
                                     seed=3)
            out["spikes"][i, j] = spikes.fisher_mua(m, code, units)
            out["lfp"][i, j] = d2(m_lfp, code, lfp_arr)
            out["eeg64"][i, j] = d2(m, code, "10-10")
        print(f"  r {r} done ({time.time() - t0:.0f} s)", flush=True)
    return out


CACHE.mkdir(parents=True, exist_ok=True)
f_grid = CACHE / "grid.pkl"
if f_grid.exists():
    res = pickle.loads(f_grid.read_bytes())
else:
    res = run_grid()
    f_grid.write_bytes(pickle.dumps(res))

# fixed number of coding cells (the Figure 2 code's) at every radius
r_fine = np.linspace(R_GRID[0], R_GRID[-1], 57)
n_ref = P0 * patch_area(RADIUS)                       # mm^2 x fraction
p_count = n_ref / np.array([patch_area(r) for r in r_fine])
n_cells = n_ref * m.kernels.density["E"]

# %% [markdown]
# ## Figure

# %%
plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 7,
                     "axes.labelsize": 6.5, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.fontsize": 5.5})


def edges(c, log=False):
    c = np.log(c) if log else np.asarray(c, float)
    e = np.concatenate([[c[0] - (c[1] - c[0]) / 2], (c[1:] + c[:-1]) / 2,
                        [c[-1] + (c[-1] - c[-2]) / 2]])
    return np.exp(e) if log else e


xe, ye = edges(R_GRID), 100 * edges(P_GRID, log=True)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True,
                        gridspec_kw=dict(wspace=0.32, left=0.07, right=0.95,
                                         top=0.86, bottom=0.17))
for axx, (key, title), lab in zip(axs, PANELS, "ABC"):
    L = np.log10(res[key])
    lo, hi = np.floor(L.min()), np.ceil(L.max())
    pm = axx.pcolormesh(xe, ye, L, cmap="Blues", vmin=lo, vmax=hi,
                        rasterized=True)
    cs = axx.contour(R_GRID, 100 * P_GRID, L, levels=np.arange(lo, hi + 1),
                     colors="0.35", linewidths=0.4,
                     negative_linestyles="solid")
    axx.clabel(cs, fmt=lambda v: f"{10 ** v:g}", fontsize=4.5)
    if L.min() < np.log10(4) < L.max():
        axx.contour(R_GRID, 100 * P_GRID, L, levels=[np.log10(4)],
                    colors="k", linewidths=0.8, linestyles="--")
    ok = p_count <= 1
    axx.plot(r_fine[ok], 100 * p_count[ok], c="#ec4647", lw=1.3)
    axx.axhline(100 * P0, c="#ec4647", lw=1.1, ls=(0, (3, 1.5)))
    axx.plot(RADIUS, 100 * P0, "o", ms=4, mfc="w", mec="k", mew=0.8)
    axx.set(yscale="log", xlim=(xe[0], xe[-1]), ylim=(ye[0], ye[-1]),
            xlabel="patch radius (mm)", title=title)
    axx.set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    cb = fig.colorbar(pm, ax=axx, fraction=0.06, pad=0.03)
    cb.set_ticks(np.arange(lo, hi + 1))
    cb.set_ticklabels([f"{10 ** v:g}" for v in np.arange(lo, hi + 1)])
    cb.ax.tick_params(labelsize=5)
    cb.ax.set_title("d′²", fontsize=6, pad=3)
    bb = axx.get_position()
    fig.text(bb.x0 - 0.05, bb.y1 + 0.03, f"({lab})", fontsize=8,
             weight="bold", va="bottom")

axs[0].set_ylabel("% of E cells coding")
axs[0].plot([], [], c="#ec4647", lw=1.3,
            label=f"{n_cells / 1e6:.1f} M coding cells")
axs[0].plot([], [], c="#ec4647", lw=1.1, ls=(0, (3, 1.5)),
            label="10 % of E cells")
axs[0].plot([], [], "o", ms=4, mfc="w", mec="k", mew=0.8,
            label="Figure 2 code")
axs[0].plot([], [], "k--", lw=0.8, label="d′ = 2 in one event")
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4,
           frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=6.5)

fig.savefig(FIG_OUT.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(FIG_OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")

# %% numbers for the text: both lines, interpolated at the grid radii
lp = np.log(P_GRID)
on_line = {}
for key, _ in PANELS:
    L = np.log(res[key])
    j10 = R_GRID.index(RADIUS)
    count = {}
    for j, r in enumerate(R_GRID):
        pc = n_ref / patch_area(r)
        if pc <= 1:
            count[r] = float(np.exp(np.interp(np.log(pc), lp, L[:, j])))
    frac = {r: float(np.exp(np.interp(np.log(P0), lp, L[:, j])))
            for j, r in enumerate(R_GRID)}
    on_line[key] = dict(count=count, fraction=frac,
                        fig2=float(np.exp(np.interp(np.log(P0), lp,
                                                    L[:, j10]))))
numbers = dict(R_GRID=R_GRID, P_GRID=P_GRID.tolist(),
               grid={k: v.tolist() for k, v in res.items()},
               n_coding_fixed=n_cells, lines=on_line,
               runtime_s=time.time() - t0)
NUM_OUT.write_text(json.dumps(numbers, indent=1))
print(f"saved {FIG_OUT}.pdf/.png and {NUM_OUT.name} "
      f"({time.time() - t0:.0f} s)")
