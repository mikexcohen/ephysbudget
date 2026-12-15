# %% [markdown]
# Decoding information budget paper, Figure 8: generalization (H5).
#
# A decoder fitted to one person (unlimited training data: the ideal linear
# decoder of that person's code) is applied to a new person whose code is
# the same but sits at a slightly different place on the cortex: both
# patches of the Figure 2 code move along the cortex by SHIFTS mm, in
# N_DIR directions in the tangent plane at the midpoint of the pair. The
# electrodes stay where they are (the same anatomical placement, or, for an
# implant, the same as the array moving relative to the code). Noise is
# unchanged.
#
# Exact: with the original (A, B) and moved (A', B') code as alternatives
# against no code, the per-bin Gram matrices give the transferred
#   d' = c^T Re(ΣΓ) c' / sqrt(c^T Re(ΣΓ) c),  c = e_A - e_B, c' = e_A' - e_B'
# and the new person's own ideal observer c'^T Re(ΣΓ) c'. Reported:
#   alpha_gen = d' |d'| / own (signed: a decoder whose output flips is < 0)
#
# Setups: recorded spikes and LFP from the two Utah arrays of Figure 2,
# EEG 64 wet, EEG 8 dry (optimal for the original code, and the common
# layout of Figure 7). No body signals, no cognitive noise.
#
# Panels:
#   A  the code on the cortex, the moved centres, and the Utah arrays
#   B  alpha_gen against the distance the code moved (median and range
#      over directions)
#   C  d'^2 of the transferred decoder and the new person's own ideal
#      observer (what a decoder calibrated on the new person could reach)
#
# Results cached in cache/figure8/<section>.pkl (delete to recompute).
# Run from any folder:
#   MPLBACKEND=Agg python papers/decbudget/figure8.py   (from the repository root)
# Output: figures/fig8.pdf (+ png) and figure8_numbers.json, next to this script.

# %%
import json
import pickle
import time

import numpy as np
import matplotlib.pyplot as plt

from ephysbudget import Params
from ephysbudget.params import ROOT
from ephysbudget.decode import spikes
from ephysbudget.decode.observers import bin_grams
from ephysbudget.sim import codes, intracranial as ic
from ephysbudget.sim.codes import Code
from ephysbudget.sim.model import Model

PAPER = ROOT / "papers" / "decbudget"
FIG_OUT = PAPER / "figures" / "fig8"
NUM_OUT = PAPER / "figure8_numbers.json"
CACHE = ROOT / "cache" / "figure8"

RADIUS, SEP0 = 10.0, 20.0                      # Figure 2 code
N_UNITS, N_MUA = 1000, 5
SHIFTS = [0, 1, 2, 3, 5, 7, 10, 14, 20, 30, 40]   # mm
N_DIR = 8

t0 = time.time()
p = Params()
p.sim.n_jobs = 8
m = Model(p)
m_dry = m.with_(instrument=dict(electrode="dry"))
a, g = m.anat, m.grid
ip = m.p.intracranial
centers0 = ic.exposed_pairs(a, SEP0, n=1, seed=0)[0]
code0 = codes.patch_set(a, centers0, RADIUS, params=m.p.code)
cmid0 = ic.nearest_exposed(a, a.pos[list(centers0)].mean(0))
arr256 = m.array("gsn256")
# electrode order of Figure 3I: run figure3.py first (section GHI)
ghi = pickle.loads((ROOT / "cache" / "figure3" /
                    "GHI_electrodes.pkl").read_bytes())
OPT8 = [str(arr256.labels[i]) for i in ghi["greedy"][:8]]
SETUPS = [("spikes", "Spikes (Utah)"), ("lfp", "LFP (Utah)"),
          ("eeg64", "EEG 64 wet"), ("opt8", "EEG 8 dry, optimal"),
          ("com8", "EEG 8 dry, common")]

# shift directions: tangent plane of the cortical envelope at the midpoint
n0 = ic.envelope_normal(a, cmid0, radius_mm=10.0)
e1 = np.cross(n0, [0.0, 0.0, 1.0])
e1 /= np.linalg.norm(e1)
e2 = np.cross(n0, e1)
ANG = 2 * np.pi * np.arange(N_DIR) / N_DIR
DIRS = [np.cos(t) * e1 + np.sin(t) * e2 for t in ANG]


def cached(name, fn):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    t = time.time()
    out = fn()
    f.write_bytes(pickle.dumps(out))
    print(f"[{name}] computed in {time.time() - t:.0f} s", flush=True)
    return out


def with_moved(moved):
    """none, A, B, A', B' as alternatives."""
    P = np.vstack([np.zeros_like(code0.patterns[0]), code0.patterns,
                   moved.patterns])
    return Code(P, "discrete", m.p.code)


utah = [ic.utah_array(a, c, ip, name=n)
        for c, n in zip(centers0, ("utahA", "utahB"))]
m_lfp = m.intracranial("lfp", utah)
arr_lfp = m_lfp.array(["utahA", "utahB"])
SITES = [u.pos for u in utah]


def grams(code5):
    units = spikes.mua_units(m, code5, SITES, N_UNITS, N_MUA, seed=3)
    out = {"spikes": spikes.mua_bin_grams(m, code5, units)[0],
           "lfp": bin_grams(m_lfp.problem("noise", code5, arr_lfp))[0],
           "eeg64": bin_grams(m.problem("noise", code5, "10-10"))[0],
           "opt8": bin_grams(m_dry.problem("noise", code5,
                                           m_dry.array(OPT8)))[0],
           "com8": bin_grams(m_dry.problem("noise", code5, "openbci8"))[0]}
    return {k: np.real(G.sum(0)) for k, G in out.items()}


def transfer(F):
    c, c2 = np.array([1.0, -1.0, 0, 0]), np.array([0, 0, 1.0, -1.0])
    d = (c @ F @ c2) / np.sqrt(c @ F @ c)
    own = c2 @ F @ c2
    return dict(d2=float(d * abs(d)), own=float(own),
                orig=float(c @ F @ c), alpha=float(d * abs(d) / own))


# %% [markdown]
# ## Transfer across shifts and directions

# %%
def run_shift():
    out = dict(moved={}, res={})
    for i, sh in enumerate(SHIFTS):
        for j, e in enumerate(DIRS):
            if sh == 0 and j > 0:
                out["res"][sh, j] = out["res"][0, 0]
                out["moved"][sh, j] = out["moved"][0, 0]
                continue
            moved = code0.relocated(a, sh * e) if sh else code0
            out["moved"][sh, j] = moved.meta["centers"]
            out["res"][sh, j] = {k: transfer(F) for k, F in
                                 grams(with_moved(moved)).items()}
        print(f"  shift {sh} mm done ({time.time() - t0:.0f} s)", flush=True)
    return out


res = cached("shift", run_shift)
print(f"all sections done ({time.time() - t0:.0f} s)", flush=True)


def table(key, q):
    """(n_shift, n_dir) array of quantity q. alpha is 0 where the new
    person's own ideal observer has no information (the code has left the
    electrodes; 0/0)."""
    if q == "alpha":
        d2, own = table(key, "d2"), table(key, "own")
        return np.divide(d2, own, out=np.zeros_like(d2), where=own > 1e-12)
    return np.array([[res["res"][sh, j][key][q] for j in range(N_DIR)]
                     for sh in SHIFTS])


# actual distance moved by the centres (mm), per shift and direction
moved_mm = np.array([[np.mean([np.linalg.norm(a.pos[c1] - a.pos[c0])
                               for c0, c1 in zip(centers0,
                                                 res["moved"][sh, j])])
                      for j in range(N_DIR)] for sh in SHIFTS])

# %% [markdown]
# ## Figure

# %%
plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 7,
                     "axes.labelsize": 6.5, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.fontsize": 5.5, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})
STY = {"spikes": dict(c="k", marker="*", ls="-"),
       "lfp": dict(c="#257de0", marker="^", ls="-"),
       "eeg64": dict(c="#00957a", marker="o", ls="-"),
       "opt8": dict(c="0.45", marker="s", ls="--"),
       "com8": dict(c="0.45", marker="D", ls=":")}
MS = 2.6

fig = plt.figure(figsize=(7.2, 2.6))
gs = fig.add_gridspec(1, 3, wspace=0.38, left=0.02, right=0.98, top=0.86,
                      bottom=0.17, width_ratios=[0.9, 1, 1])
ax = {k: fig.add_subplot(gs[0, i]) for i, k in enumerate("ABC")}
for k, axx in ax.items():
    axx.text(-0.12 if k == "A" else -0.22, 1.12 if k == "A" else 1.06,
             f"({k})",
             transform=axx.transAxes, fontsize=8, weight="bold",
             va="bottom")

# (A) the code on the cortex, moved centres, Utah arrays (lateral view)
axx = ax["A"]
hemi = int(a.hemi[centers0[0]])
view = "lateral-left" if hemi == 0 else "lateral-right"
sgn = -1 if hemi == 0 else 1
xy = lambda P: np.c_[sgn * P[:, 1], P[:, 2]]
vals = code0.patterns[0] - code0.patterns[1]
from ephysbudget import viz                                   # noqa: E402
viz.plot_cortex(a, vals, view=view, ax=axx, cmap="RdBu_r", s=7,
                vmin=-1, vmax=1, roi_outline=False)
c0 = xy(a.pos[list(centers0)])
for sh, mk in ((10, "o"), (20, "o")):
    for j in range(N_DIR):
        q = xy(a.pos[list(res["moved"][sh, j])])
        axx.scatter(q[:, 0], q[:, 1], s=4 if sh == 10 else 7, marker=mk,
                    facecolors="none", edgecolors="k", lw=0.4, zorder=4)
for u in utah:
    q = xy(u.pos)
    axx.scatter(q[:, 0].mean(), q[:, 1].mean(), s=10, marker="s", c="k",
                zorder=5)
ctr = c0.mean(0)
axx.set(xlim=(ctr[0] - 45, ctr[0] + 45), ylim=(ctr[1] - 40, ctr[1] + 40),
        title="Code moved (nominal 10 and 20 mm)")
axx.text(0.02, 0.02, "squares: Utah arrays\ncircles: moved centres",
         transform=axx.transAxes, fontsize=5, va="bottom")

# (B) alpha_gen, (C) transferred d'^2 and the new person's own ideal,
# against the median distance the centres actually moved (nominal shifts
# that move them no further than a smaller one are dropped)
keep = [i for i, sh in enumerate(SHIFTS) if sh not in (1, 3)]
xm = np.median(moved_mm, 1)[keep]
for k, lab in SETUPS:
    A = table(k, "alpha")[keep]
    st = dict(STY[k], ls="-", ms=MS, lw=1.0)
    ax["B"].plot(xm, np.median(A, 1), label=lab, **st)
    D = np.median(table(k, "d2")[keep], 1)
    own = np.median(table(k, "own")[keep], 1)
    ax["C"].plot(xm, np.where(D > 0, D, np.nan), **st)
    ax["C"].plot(xm, np.where(own > 0, own, np.nan), c=st["c"], ls="--",
                 lw=0.8, marker=st["marker"], ms=MS, mfc="w", mew=0.6)
ax["B"].axhline(0, c="0.7", lw=0.5, zorder=0)
ax["B"].set(xlim=(-1, 36), ylim=(-0.3, 1.05),
            xlabel="distance the code moved (mm)",
            ylabel=r"$\alpha_{\mathrm{gen}}$ (transferred / own ideal)",
            title="Decoder from one person, applied to another")
ax["C"].set(xlim=(-1, 36), yscale="log", ylim=(1e-3, 2000),
            xlabel="distance the code moved (mm)", ylabel="d′² per event",
            title="Transferred decoder vs. own ideal observer")
ax["B"].legend(loc="upper right", fontsize=5.3)
from matplotlib.lines import Line2D                          # noqa: E402
ax["C"].legend([Line2D([], [], c="0.3", lw=1.0, marker="o", ms=MS),
                Line2D([], [], c="0.3", ls="--", lw=0.8, marker="o", ms=MS,
                       mfc="w", mew=0.6)],
               ["decoder of the first person",
                "new person's own ideal observer"],
               loc="upper right", fontsize=5.3)

fig.savefig(FIG_OUT.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(FIG_OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")

# %% numbers for the text
numbers = dict(shifts=SHIFTS, n_dir=N_DIR, opt8_electrodes=OPT8,
               moved_mm_median=np.median(moved_mm, 1).tolist(),
               **{k: dict(alpha_median=np.median(table(k, "alpha"), 1).tolist(),
                          alpha_min=table(k, "alpha").min(1).tolist(),
                          alpha_max=table(k, "alpha").max(1).tolist(),
                          d2_median=np.median(table(k, "d2"), 1).tolist(),
                          own_median=np.median(table(k, "own"), 1).tolist())
                  for k, _ in SETUPS},
               runtime_s=time.time() - t0)
NUM_OUT.write_text(json.dumps(numbers, indent=1))
print(f"saved {FIG_OUT}.pdf/.png and {NUM_OUT.name} "
      f"({time.time() - t0:.0f} s)")
