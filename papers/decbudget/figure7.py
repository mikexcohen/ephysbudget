# %% [markdown]
# Decoding information budget paper, Figure 7: decoder efficiency (H4).
#
# Code of Figure 2 (patch pair A vs B, 10 % of E cells). Shrinkage LDA
# (Ledoit-Wolf) on window means (10 x 100 ms per channel), trained on n
# events per class, for three setups:
#   64 wet   10-10 system (common research EEG)
#   8 dry    the 8 best electrodes for this code (Figure 3I order)
#   8 dry    a common consumer layout (Fp1, Fp2, C3, C4, P7, P8, O1, O2)
# and four conditions: no body signals or cognitive noise; body signals
# (sparse, large eye blinks plus the Gaussian eye-movement and muscle
# noise of Figure 6); cognitive noise (kappa = KAPPA, Figure 6E); both.
#
# Features are drawn directly in feature space (decoders.FeatureSim): window
# means are linear in the data, so their Gaussian part follows from the
# noise spectra, and the non-Gaussian parts (blinks, cognitive noise) are
# added per event. Trained decoders are scored semi-analytically (exact
# Gaussian part, Monte Carlo over the non-Gaussian parts) as the
# accuracy-equivalent d'^2 = (2 Phi^-1(accuracy))^2.
#
# Panels:
#   A  electrode positions on the topography of the code
#   B-D  learning curves: d'^2 per event (mean over repeats) against
#        training events per class, as a fraction of the ideal observer
#        without body signals or cognitive noise; short lines at right,
#        LDA with unlimited training data
#
# Results cached in cache/figure7/<section>.pkl (delete to recompute).
# Run from any folder:
#   MPLBACKEND=Agg python papers/decbudget/figure7.py   (from the repository root)
# Output: figures/fig7.pdf (+ png) and figure7_numbers.json, next to this script.

# %%
import json
import pickle
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from ephysbudget import Params
from ephysbudget.params import ROOT
from ephysbudget.decode import cognitive as cg, decoders as dc
from ephysbudget.decode.observers import fisher, bin_grams
from ephysbudget.sim import codes, intracranial as ic
from ephysbudget.sim.codes import Code
from ephysbudget.sim.model import Model, SensorProblem
from ephysbudget.sim.noise import SpectralNoise

PAPER = ROOT / "papers" / "decbudget"
FIG_OUT = PAPER / "figures" / "fig7"
NUM_OUT = PAPER / "figure7_numbers.json"
CACHE = ROOT / "cache" / "figure7"

RADIUS, SEP0 = 10.0, 20.0                      # Figure 2 code
N_BINS = 10                                    # window means per channel
KAPPA = 0.5                                    # cognitive noise severity
KAPPA_AT1 = dict(cv=0.5, jitter_s=0.05, lapse=0.25)   # as Figure 6E
BLINKS = dc.Blinks()                           # 18/min, 100 µV, 200 ms
N_TRAIN = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000,
           50000, 100000]                      # events per class
N_DRAW = 50000                                 # scoring draws per class

t0 = time.time()
p = Params()
p.sim.n_jobs = 8
m = Model(p)
m_dry = m.with_(instrument=dict(electrode="dry"))
a, g = m.anat, m.grid
centers0 = ic.exposed_pairs(a, SEP0, n=1, seed=0)[0]
code0 = codes.patch_set(a, centers0, RADIUS, params=m.p.code)
# A and B as alternatives 1, 2 against no code (decode.cognitive)
code3 = Code(np.vstack([np.zeros_like(code0.patterns[0]), code0.patterns]),
             "discrete", m.p.code)
arr256 = m.array("gsn256")
# electrode order of Figure 3I: run figure3.py first (section GHI)
ghi = pickle.loads((ROOT / "cache" / "figure3" /
                    "GHI_electrodes.pkl").read_bytes())
OPT8 = [str(arr256.labels[i]) for i in ghi["greedy"][:8]]
SETUPS = [("eeg64", "64 wet", m, "10-10"),
          ("opt8", "8 dry, optimal", m_dry, OPT8),
          ("com8", "8 dry, common", m_dry, "openbci8")]
CONDS = [("base", "no body signals or cognitive noise", False, False),
         ("body", "body signals (sparse blinks)", True, False),
         ("cog", f"cognitive noise (κ = {KAPPA:g})", False, True),
         ("both", "both", True, True)]
CN = cg.CognitiveNoise.at(KAPPA, **KAPPA_AT1)
PAIR = (0, 1)                                  # A, B in the contrasts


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


def without_blink(prob):
    """prob without the Gaussian blink noise (replaced by sparse blinks)."""
    comps = [c for c in prob.noise.comps if c.name != "body:blink"]
    return SensorProblem(prob.terms, SpectralNoise(comps), prob.weights,
                         prob.array)


def problems(mm, lay):
    arr = mm.array(lay)
    return dict(arr=arr, noise=mm.problem("noise", code3, arr),
                body=mm.problem("body", code3, arr),
                topo=mm.body.T(arr, ["blink"])[:, 0])


def feature_sim(pr, body, cog):
    prob = without_blink(pr["body"]) if body else pr["noise"]
    return dc.FeatureSim(prob, g, N_BINS, cn=CN if cog else None,
                         blinks=BLINKS if body else None,
                         blink_topo=pr["topo"], pair=PAIR)


def n_reps(n):
    return 100 if n <= 1000 else 20 if n <= 5000 else 10 if n <= 20000 \
        else 4


# %% [markdown]
# ## Ideal observer (all frequencies) for reference
#
# Body: blinks as Gaussian noise of the same power (Figure 6F); a
# blink-aware observer could do better. Cognitive noise: accuracy-equivalent
# ideal observer of decode.cognitive.

# %%
def run_ideal():
    c = np.array([1.0, -1.0])
    out = {}
    for key, _, mm, lay in SETUPS:
        pr = problems(mm, lay)
        r = {}
        for ck, _, body, cog in CONDS:
            prob = pr["body"] if body else pr["noise"]
            if not cog:
                r[ck] = float(c @ fisher(prob) @ c)
                continue
            G, b = bin_grams(prob)
            G, f = cg.trim_bins(G, g.f[b], 1e-9)
            n_mc = 4_000_000 if key != "eeg64" else 1_000_000
            r[ck] = cg.accuracy_d2(G, f, CN, n_mc=n_mc, seed=1)["ideal"]
        out[key] = r
        print(f"  ideal {key}: {r} ({time.time() - t0:.0f} s)", flush=True)
    return out


res_ideal = cached("ideal", run_ideal)

# %% [markdown]
# ## Learning curves

# %%
def run_curves():
    out = {}
    for key, _, mm, lay in SETUPS:
        pr = problems(mm, lay)
        for ck, _, body, cog in CONDS:
            fs = feature_sim(pr, body, cog)
            w, b = fs.asymptote()
            asym = fs.accuracy_d2(w, b, N_DRAW, seed=7)[0]
            d2 = []
            for i, n in enumerate(N_TRAIN):
                vals = []
                for r in range(n_reps(n)):
                    rng = np.random.default_rng([i, r])
                    X, y = fs.sample(n, rng)
                    clf = LinearDiscriminantAnalysis(
                        solver="lsqr", shrinkage="auto").fit(X, y)
                    vals.append(fs.accuracy_d2(clf.coef_[0],
                                               clf.intercept_[0], N_DRAW,
                                               seed=r)[0])
                d2.append(vals)
            out[key, ck] = dict(asym=asym, d2=d2,
                                mean=np.array([np.mean(v) for v in d2]))
            print(f"  {key} {ck}: asym {asym:.4g}, n=1e5 "
                  f"{out[key, ck]['mean'][-1]:.4g} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    return out


res_curves = cached("curves", run_curves)
print(f"all sections done ({time.time() - t0:.0f} s)", flush=True)

# %% [markdown]
# ## Figure

# %%
plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 7,
                     "axes.labelsize": 6.5, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.fontsize": 5.5, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {"base": "0.2", "body": "#8a6fd1", "cog": "#257de0", "both": "#ec4647"}
MK = {"base": "o", "body": "s", "cog": "^", "both": "D"}
LS = {"base": "-", "body": "--", "cog": "-.", "both": ":"}
C64, C8 = "#00957a", "0.45"
MS = 2.4

fig = plt.figure(figsize=(7.2, 5.0))
gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.45, left=0.08,
                      right=0.97, top=0.94, bottom=0.09)
ax = {"A": fig.add_subplot(gs[0, 0]), "B": fig.add_subplot(gs[0, 1]),
      "C": fig.add_subplot(gs[1, 0]), "D": fig.add_subplot(gs[1, 1])}
for k, axx in ax.items():
    axx.text(-0.12, 1.06, f"({k})", transform=axx.transAxes, fontsize=8,
             weight="bold", va="bottom")

# (A) electrode positions on the code topography (azimuthal projection)
axx = ax["A"]
mst = m.eeg.master
P = mst.pos[arr256.idx]
ctr = np.linalg.lstsq(np.c_[2 * P, np.ones(len(P))], (P ** 2).sum(1),
                      rcond=None)[0][:3]               # sphere fit


def flat(pos):
    v = pos - ctr
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    th = np.arccos(np.clip(v[:, 2], -1, 1)) / (np.pi / 2)
    ph = np.arctan2(v[:, 1], v[:, 0])
    return np.c_[th * np.cos(ph), th * np.sin(ph)]


xy = flat(P)
lay = {key: mm.array(l) for key, _, mm, l in SETUPS}
R = 1.05 * max(np.hypot(*flat(mst.pos[lay[k].idx]).T).max() for k in lay)
gx = np.linspace(-R, R, 300)
GX, GY = np.meshgrid(gx, gx)
topo = ghi["topo"]
Z = griddata(xy, topo, (GX, GY), method="cubic")
Z = np.where(np.isnan(Z), griddata(xy, topo, (GX, GY), method="nearest"), Z)
Z[np.hypot(GX, GY) > R] = np.nan
vmax = np.abs(topo).max()
axx.contourf(GX, GY, Z, levels=np.linspace(-vmax, vmax, 15), cmap="RdBu_r",
             extend="both", alpha=0.6)
th = np.linspace(0, 2 * np.pi, 200)
axx.plot(R * np.cos(th), R * np.sin(th), c="k", lw=0.6)
axx.plot(R * np.array([-0.08, 0, 0.08]), R * np.array([0.997, 1.1, 0.997]),
         c="k", lw=0.6)                                          # nose
for key, lab, mk, kw in (
        ("eeg64", "64 wet (10-10)", "o", dict(s=6, c="0.35", lw=0)),
        ("opt8", "8 dry, optimal", "s", dict(s=16, c="k", lw=0)),
        ("com8", "8 dry, common", "D", dict(s=14, facecolors="w",
                                            edgecolors="k", lw=0.8))):
    q = flat(mst.pos[lay[key].idx])
    axx.scatter(q[:, 0], q[:, 1], marker=mk, label=lab, zorder=3, **kw)
axx.set(aspect="equal", xlim=(-1.02 * R, 1.02 * R), ylim=(-1.02 * R, 1.12 * R),
        title="Electrodes and the code (A − B)")
axx.axis("off")
axx.legend(loc="center left", bbox_to_anchor=(0.97, 0.5), fontsize=5.5,
           handletextpad=0.3)

# (B-D) learning curves, as a fraction of the ideal observer without body
# signals or cognitive noise
for pk, (key, lab, _, _) in zip("BCD", SETUPS):
    axx = ax[pk]
    top = res_ideal[key]["base"]
    for ck, clab, *_ in CONDS:
        r = res_curves[key, ck]
        axx.plot(N_TRAIN, r["mean"] / top, c=COL[ck], ls=LS[ck],
                 marker=MK[ck], ms=MS, lw=1.0, label=clab)
        axx.plot([N_TRAIN[-1] * 1.7, N_TRAIN[-1] * 2.8], [r["asym"] / top] * 2,
                 c=COL[ck], lw=1.4, solid_capstyle="butt")
    axx.axhline(1, c="0.6", ls="--", lw=0.7, zorder=0)
    axx.axhline(0, c="0.85", lw=0.5, zorder=0)
    axx.text(N_TRAIN[0], 1.02, "ideal observer", fontsize=5, color="0.4",
             va="bottom")
    axx.set(xscale="log", ylim=(-0.05, 1.12), xlim=(7, N_TRAIN[-1] * 3.4),
            title=f"{lab} (ideal d′² = {top:.2g})",
            xlabel="training events per class",
            ylabel="d′² / ideal observer")
    axx.set_xticks([10, 100, 1000, 1e4, 1e5],
                   ["10", "100", "1000", "10⁴", "10⁵"])
ax["B"].legend(loc="upper left", bbox_to_anchor=(0, 0.88), fontsize=5.3)

fig.savefig(FIG_OUT.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(FIG_OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")

# %% numbers for the text


def jsonable(x):
    if isinstance(x, dict):
        return {(k if isinstance(k, str) else "/".join(map(str, k))):
                jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


numbers = dict(n_train=N_TRAIN, kappa=KAPPA, blinks=BLINKS.__dict__,
               opt8=OPT8, ideal=res_ideal,
               curves={k: dict(asym=v["asym"], mean=v["mean"])
                       for k, v in res_curves.items()},
               runtime_s=time.time() - t0)
NUM_OUT.write_text(json.dumps(jsonable(numbers), indent=1))
print(f"saved {FIG_OUT}.pdf/.png and {NUM_OUT.name} "
      f"({time.time() - t0:.0f} s)")
