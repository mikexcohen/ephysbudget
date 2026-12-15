# %% [markdown]
# Decoding information budget paper, Figure 5: measurement noise (H2).
#
# Instrument noise (amplifier white + electrode 1/f) is independent at each
# electrode. Panels:
#   A  noise spectra at one scalp electrode: brain noise (avg ref) vs wet and
#      dry instrument noise
#   B  d'^2 against the number of electrodes (evenly spread, and the
#      wet-optimal order of Figure 3I), without instrument noise, wet, dry
#   C  channel counts compared: evenly spread 32, 64, 128, 256 electrodes,
#      wet vs dry
#   D  PCA compression: d'^2 of the first k principal components (k = 5-63)
#      of 64- and 256-electrode data; is k dimensions from 256 electrodes
#      better than k from 64?
#   E  bad channels: k electrodes with 10x the noise amplitude (100x the
#      PSD), at random (median of 50 draws) or at the peak of the code's
#      topography, EEG 64 and 256
#   F  code duration x electrode noise level (EEG 64): can longer codes
#      make up for noise?
#
# EEG montages are subsets of GSN-256 (as Figure 3G-I: exact, each subset
# with its own average reference). In these reference-free coordinates the
# instrument noise is isotropic, so PCA of the data finds the same
# components with or without it (those of the brain noise).
#
# The first version of this figure (information per frequency, spatial
# modes, noise sweep, code duration) is in archive/figure5_v1/.
#
# Results cached in cache/figure5/<section>.pkl (delete to recompute).
# Run from any folder:
#   MPLBACKEND=Agg python papers/decbudget/figure5.py   (from the repository root)
# Output: figures/fig5.pdf (+ png) and figure5_numbers.json, next to this script.

# %%
import json
import pickle
import time

import numpy as np
import matplotlib.pyplot as plt

from ephysbudget import Params
from ephysbudget.params import ROOT
from ephysbudget.decode.observers import fisher
from ephysbudget.sim import codes, intracranial as ic
from ephysbudget.sim.arrays import ref_free_basis, farthest_point_order
from ephysbudget.sim.model import Model, SensorProblem
from ephysbudget.sim.noise import Component, SpectralNoise, \
    ELECTRODE_PRESETS

PAPER = ROOT / "papers" / "decbudget"
FIG_OUT = PAPER / "figures" / "fig5"
NUM_OUT = PAPER / "figure5_numbers.json"
CACHE = ROOT / "cache" / "figure5"

RADIUS, SEP0 = 10.0, 20.0                # Figure 2 code
N_EVEN = [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
N_C = [32, 64, 128, 256]                 # panel C channel counts
K_PCA = list(range(5, 64))               # panel D dimensions
K_BAD, N_DRAW, BAD_PSD = [1, 2, 4, 8, 16], 50, 100.0
FWHM_MS = np.geomspace(25, 500, 21)      # panel F code durations
RMS_F = np.geomspace(0.1, 30, 25)        # panel F noise (µV RMS, 1-40 Hz)
TRIAL_F = 4.0                            # panel F event window (s)
RMS_BAND = (1.0, 40.0)
FWHM_PER_SD = 2 * np.sqrt(2 * np.log(2))

t0 = time.time()
p = Params()
p.sim.n_jobs = 8
m = Model(p)
a, g = m.anat, m.grid
centers0 = ic.exposed_pairs(a, SEP0, n=1, seed=0)[0]
code0 = codes.patch_set(a, centers0, RADIUS, params=m.p.code)

arr256 = m.array("gsn256")
P256 = m.problem("noise", code0, arr256)          # wet
Q = arr256.basis                                  # (256, 255)
gsn_pos = m.eeg.master.pos[arr256.idx]
pos_of = {int(i): k for k, i in enumerate(arr256.idx)}
I64 = [pos_of[int(i)] for i in m.array("10-10").idx]
ALL = list(range(256))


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


def density(white, pink, grid=g):
    """One-sided instrument density (µV^2/Hz) on the frequency grid."""
    return white ** 2 + pink ** 2 / grid.f_safe()


WET, DRY = density(*ELECTRODE_PRESETS["wet"]), density(*ELECTRODE_PRESETS["dry"])
NOISES = {"none": None, "wet": WET, "dry": DRY}


def rms(G, band=RMS_BAND):
    """RMS (µV) of a one-sided density G in a band."""
    return float(np.sqrt(g.band_variance(g.density_to_psd(G), band)))


RMS_WET, RMS_DRY = rms(WET), rms(DRY)


def with_instrument(prob, G, grid=g):
    """prob with its instrument noise replaced by iid density G (None: no
    instrument noise)."""
    comps = [c for c in prob.noise.comps if c.group != "instrument"]
    if G is not None:
        comps.append(Component("instrument", np.eye(prob.d),
                               grid.density_to_psd(G), "instrument"))
    return SensorProblem(prob.terms, SpectralNoise(comps), prob.weights,
                         prob.array)


def project(T, prob):
    """The problem seen through the linear map T (k x d)."""
    return SensorProblem([(T @ G, s) for G, s in prob.terms],
                         prob.noise.transform(T.T), prob.weights, prob.array)


def subset_map(S):
    """GSN subset S with its own average reference, from the 255-dim
    reference-free coordinates of the 256-channel problem."""
    return ref_free_basis(len(S)).T @ Q[np.asarray(S)]


def d2(prob):
    return float(fisher(prob)[0, 0])


assert np.isclose(d2(project(subset_map(I64), P256)),
                  d2(m.problem("noise", code0, "10-10")), rtol=1e-6)

# %% [markdown]
# ## (A) Noise spectra at the electrode where the code is largest

# %%
def run_A():
    G, s = P256.terms[0]
    sig = np.abs((Q @ G[:, 0])[:, None] * s[None, :]) ** 2    # (256, F)
    j = int(np.argmax((sig * g.weights).sum(1)))               # peak channel
    brain = np.zeros(g.F)
    for c in P256.noise.comps:
        if c.group in ("shot", "bg"):
            brain += np.real(c.psd * (Q[j] @ c.C @ Q[j]))
    return dict(f=g.f, peak=j, brain=brain * 2 / g.fs,         # µV^2/Hz
                wet=WET, dry=DRY)


res_A = cached("A_spectra", run_A)

# %% [markdown]
# ## (B, C) Number of electrodes x electrode type

# %%
def run_G():
    even = farthest_point_order(gsn_pos)
    # electrode order of Figure 3I: run figure3.py first (section GHI)
    ghi = pickle.loads((ROOT / "cache" / "figure3" /
                        "GHI_electrodes.pkl").read_bytes())
    greedy = list(ghi["greedy"])
    out = dict(n_even=N_EVEN, n_greedy=list(range(2, len(greedy) + 1)))
    for nk, Gn in NOISES.items():
        pr = with_instrument(P256, Gn)
        out["even", nk] = np.array([d2(project(subset_map(even[:n]), pr))
                                    for n in N_EVEN])
        out["greedy", nk] = np.array([d2(project(subset_map(greedy[:n]), pr))
                                      for n in out["n_greedy"]])
    return out


res_G = cached("G_electrodes", run_G)     # same cache as the first version

# %% [markdown]
# ## (D) PCA compression
#
# PCA of the data covariance (brain + wet instrument noise, summed over the
# analysis band; the code adds a negligible amount) of each montage; the
# ideal observer then sees only the first k components. Instrument noise is
# isotropic in these coordinates, so the components are the same for all
# electrode types.

# %%
def pca_map(S):
    T = subset_map(S)
    pr = project(T, with_instrument(P256, WET))
    C = sum(g.band_variance(c.psd) * c.C for c in pr.noise.comps).real
    lam, V = np.linalg.eigh(0.5 * (C + C.T))
    return V[:, ::-1].T @ T, lam[::-1]        # rows: components, largest first


def run_D():
    out = {}
    for key, S in (("eeg256", ALL), ("eeg64", I64)):
        W, lam = pca_map(S)
        out[key, "lam"] = lam
        for nk, Gn in NOISES.items():
            pr = with_instrument(P256, Gn)
            out[key, nk] = np.array([d2(project(W[:k], pr)) for k in K_PCA])
            out[key, nk, "all"] = d2(project(W, pr))
        print(f"  D {key} done ({time.time() - t0:.0f} s)", flush=True)
    return out


res_D = cached("D_pca", run_D)

# %% [markdown]
# ## (E) Bad channels

# %%
def run_H():
    G, s = P256.terms[0]
    topo = np.abs(Q @ G[:, 0])                 # |A - B| at each electrode
    rng = np.random.default_rng(0)
    out = {}
    for key, S in (("eeg256", ALL), ("eeg64", I64)):
        T = subset_map(S)
        base = d2(project(T, P256))
        at_code = [S[i] for i in np.argsort(-topo[S])]
        out[key, "base"] = base
        for how in ("code", "random"):
            vals = []
            for k in K_BAD:
                draws = [at_code[:k]] if how == "code" else \
                    [list(rng.choice(S, k, replace=False))
                     for _ in range(N_DRAW)]
                v = []
                for bad in draws:
                    extra = Component("bad", Q[bad].T @ Q[bad], (BAD_PSD - 1)
                                      * g.density_to_psd(WET), "instrument")
                    pr = SensorProblem(P256.terms, P256.noise.plus(extra),
                                       P256.weights, P256.array)
                    v.append(d2(project(T, pr)) / base)
                vals.append(np.median(v))
            out[key, how] = np.array(vals)
        print(f"  H {key} done ({time.time() - t0:.0f} s)", flush=True)
    return out


res_H = cached("H_bad", run_H)            # same cache as the first version

# %% [markdown]
# ## (F) Code duration x electrode noise level (EEG 64)
#
# The rate bump's width (FWHM) from 25 to 500 ms (the Figure 2 code: 188 ms;
# fixed peak rate, so a longer code has more spikes). The event window is
# 4 s here: in the 1 s window of the other figures, the periodic copies of
# a 500 ms bump overlap and flatten it. The instrument noise has the wet
# spectrum, scaled to RMS_F (µV RMS in 1-40 Hz; wet preset 1.1, dry 6.2);
# the presets themselves (dry: steeper spectrum) are computed separately.

# %%
def run_F():
    p4 = Params()
    p4.sim.n_jobs, p4.sim.trial_s = 8, TRIAL_F
    m4 = Model(p4)
    g4 = m4.grid
    c4 = codes.patch_set(m4.anat, centers0, RADIUS, params=m4.p.code)
    wet4 = density(*ELECTRODE_PRESETS["wet"], grid=g4)
    noises4 = {"none": None, "wet": wet4,
               "dry": density(*ELECTRODE_PRESETS["dry"], grid=g4)}
    out = dict(grid=np.full((len(RMS_F), len(FWHM_MS)), np.nan),
               **{nk: np.full(len(FWHM_MS), np.nan) for nk in noises4})
    for j, fw in enumerate(FWHM_MS):
        code = c4.with_(profile_sd_s=fw / 1e3 / FWHM_PER_SD)
        pr = m4.problem("noise", code, "10-10")
        out["grid"][:, j] = [d2(with_instrument(pr, wet4 * (r / RMS_WET) ** 2,
                                                g4)) for r in RMS_F]
        for nk, Gn in noises4.items():
            out[nk][j] = d2(with_instrument(pr, Gn, g4))
        print(f"  F {fw:.0f} ms done ({time.time() - t0:.0f} s)", flush=True)
    return out


res_F = cached("F_duration_noise_4s", run_F)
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
C256, C64 = "#00594a", "#00957a"
C_WET, C_DRY = "#257de0", "#c2a14a"
LS = {"none": "-", "wet": "--", "dry": ":"}
LAB = {"none": "no instrument noise", "wet": "wet", "dry": "dry"}

MK = {"none": "D", "wet": "o", "dry": "s"}     # marker per noise type
MS = 2.2

fig = plt.figure(figsize=(7.2, 4.6))
gs = fig.add_gridspec(2, 3, wspace=0.5, hspace=0.6, left=0.07, right=0.97,
                      top=0.94, bottom=0.09)
ax = {k: fig.add_subplot(gs[i // 3, i % 3]) for i, k in enumerate("ABCDEF")}
for k, axx in ax.items():
    axx.text(-0.3, 1.06, f"({k})", transform=axx.transAxes, fontsize=8,
             weight="bold", va="bottom")

# (A) spectra at the peak electrode
axx, r = ax["A"], res_A
f = r["f"]
sel = (f >= 0.5) & (f <= 200)
axx.plot(f[sel], np.sqrt(r["brain"][sel]), c="0.25", lw=1.1,
         label="brain (one electrode)")
axx.plot(f[sel], np.sqrt(r["wet"][sel]), c=C_WET, lw=1.0,
         label="instrument, wet")
axx.plot(f[sel], np.sqrt(r["dry"][sel]), c=C_DRY, lw=1.0,
         label="instrument, dry")
axx.set(xscale="log", yscale="log", xlabel="frequency (Hz)",
        ylabel="noise (µV/√Hz)", title="Noise spectra", ylim=(0.005, 15))
axx.legend(loc="lower left")

# (B) electrodes x electrode type; markers at the evenly spread counts
axx = ax["B"]
rg = res_G
at_even = [i for i, n in enumerate(rg["n_greedy"]) if n in N_EVEN]
for nk in NOISES:
    axx.plot(rg["n_even"], rg["even", nk], c="0.45", lw=1.0, ls=LS[nk],
             marker=MK[nk], ms=MS)
    axx.plot(rg["n_greedy"], rg["greedy", nk], c=C256, lw=1.0, ls=LS[nk],
             marker=MK[nk], ms=MS, markevery=at_even)
h = [plt.Line2D([], [], c="0.45", lw=1), plt.Line2D([], [], c=C256, lw=1)] + \
    [plt.Line2D([], [], c="0.3", lw=1, ls=LS[nk], marker=MK[nk], ms=MS)
     for nk in NOISES]
axx.legend(h, ["evenly spread", "optimal (Fig. 3I)"]
           + [LAB[nk] for nk in NOISES], loc="upper left", handlelength=2.2)
axx.set(xscale="log", yscale="log", xlabel="EEG electrodes",
        ylabel="d′² per event", title="Electrodes and noise",
        ylim=(5e-3, 100))

# (C) channel counts, evenly spread, wet vs dry
axx = ax["C"]
iC = [N_EVEN.index(n) for n in N_C]
x = np.arange(len(N_C))
for dx, nk, col in ((-0.2, "wet", C_WET), (0.2, "dry", C_DRY)):
    y = rg["even", nk][iC]
    axx.bar(x + dx, y, width=0.38, color=col, label=nk)
    for xi, yi in zip(x + dx, y):
        axx.text(xi, yi * 1.15, f"{yi:.2g}", ha="center", va="bottom",
                 fontsize=5)
axx.set_xticks(x, [str(n) for n in N_C])
axx.set(yscale="log", xlabel="EEG electrodes (evenly spread)",
        ylabel="d′² per event", title="Channel count, wet vs dry",
        ylim=(0.01, 2))
axx.legend(loc="upper left")

# (D) PCA compression; all components: a short segment at "all"
axx = ax["D"]
X_ALL = 72
every = [K_PCA.index(k) for k in range(10, 61, 10)]
for key, col in (("eeg256", C256), ("eeg64", C64)):
    for nk in NOISES:
        axx.plot(K_PCA, res_D[key, nk], c=col, lw=1.0, ls=LS[nk],
                 marker=MK[nk], ms=MS, markevery=every)
        y = res_D[key, nk, "all"]
        axx.plot([X_ALL - 5, X_ALL + 5], [y, y], c=col, lw=1.0, ls=LS[nk],
                 clip_on=False)
        axx.plot(X_ALL, y, c=col, marker=MK[nk], ms=MS + 0.6,
                 clip_on=False)
axx.axvline(64.5, c="0.8", lw=0.5, zorder=0)
h = [plt.Line2D([], [], c=C256, lw=1), plt.Line2D([], [], c=C64, lw=1)] \
    + [plt.Line2D([], [], c="0.3", lw=1, ls=LS[nk], marker=MK[nk], ms=MS)
       for nk in NOISES]
axx.legend(h, ["from 256 electrodes", "from 64 electrodes"]
           + [LAB[nk] for nk in NOISES], loc="upper left", handlelength=2.2)
axx.set(yscale="log", xlim=(3, 77), ylim=(3e-3, 30),
        xlabel="principal components kept", ylabel="d′² per event",
        title="PCA compression")
axx.set_xticks([10, 20, 30, 40, 50, 60, X_ALL],
               ["10", "20", "30", "40", "50", "60", "all"])

# (E) bad channels
axx = ax["E"]
for key, col in (("eeg256", C256), ("eeg64", C64)):
    for how, ls, mk in (("code", "-", "o"), ("random", "--", "s")):
        axx.plot(K_BAD, res_H[key, how], c=col, ls=ls, lw=1.0, marker=mk,
                 ms=MS + 0.3, label=f"EEG {key[3:]}, "
                 f"{'at code' if how == 'code' else 'random'}")
axx.set_xscale("log", base=2)
axx.set_xticks(K_BAD, [str(k) for k in K_BAD])
axx.set_xticks([], minor=True)
axx.set(ylim=(0, 1.02), xlabel="bad electrodes (10× noise)",
        ylabel="d′² (fraction of none bad)", title="Bad channels")
axx.legend(loc="lower left", handlelength=2.2)

# (F) code duration x noise level (EEG 64)
axx = ax["F"]


def edges_log(c):
    c = np.log(c)
    e = np.concatenate([[c[0] - (c[1] - c[0]) / 2], (c[1:] + c[:-1]) / 2,
                        [c[-1] + (c[-1] - c[-2]) / 2]])
    return np.exp(e)


L = np.log10(res_F["grid"])
LEV_F = np.log10([0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
pm = axx.pcolormesh(edges_log(FWHM_MS), edges_log(RMS_F), L, cmap="Blues",
                    vmin=np.log10(0.003), vmax=np.log10(3), rasterized=True)
cs = axx.contour(FWHM_MS, RMS_F, L, levels=LEV_F, colors="0.3",
                 linewidths=0.5, negative_linestyles="solid")
axx.clabel(cs, fmt=lambda v: f"{10 ** v:.2g}", fontsize=4.5)
if L.min() < np.log10(4) < L.max():
    axx.contour(FWHM_MS, RMS_F, L, levels=[np.log10(4)], colors="k",
                linewidths=0.8, linestyles="--")
for rr, col, lab in ((RMS_WET, C_WET, "wet"), (RMS_DRY, C_DRY, "dry")):
    axx.axhline(rr, c=col, lw=1.0)
    axx.text(28, rr * 1.12, lab, color=col, fontsize=5.5, ha="left",
             va="bottom", weight="bold",
             bbox=dict(fc="w", ec="none", alpha=0.85, pad=0.6))
fw0 = m.p.code.profile_sd_s * FWHM_PER_SD * 1e3
axx.plot(fw0, RMS_WET, "o", ms=4, mfc="w", mec="k", mew=0.8)
axx.set(xscale="log", yscale="log", xlabel="code duration (FWHM, ms)",
        ylabel="electrode noise (µV RMS, 1–40 Hz)",
        title="Code duration and noise (EEG 64)")
axx.set_xticks([25, 50, 100, 200, 500], ["25", "50", "100", "200", "500"])
axx.set_xticks([], minor=True)
axx.set_yticks([0.1, 0.3, 1, 3, 10, 30], ["0.1", "0.3", "1", "3", "10", "30"])
axx.set_yticks([], minor=True)
cb = fig.colorbar(pm, ax=axx, fraction=0.07, pad=0.03)
cb.set_ticks(np.log10([0.01, 0.1, 1]), labels=["0.01", "0.1", "1"])
cb.ax.tick_params(labelsize=5)
cb.set_label("d′² per event", fontsize=6, labelpad=1)


fig.savefig(FIG_OUT.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(FIG_OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")

# %% numbers for the text
numbers = dict(
    peak_channel=int(res_A["peak"]),
    spectra_uV_rtHz={str(ff): dict(
        brain=float(np.sqrt(np.interp(ff, f, res_A["brain"]))),
        wet=float(np.sqrt(np.interp(ff, f, WET))),
        dry=float(np.sqrt(np.interp(ff, f, DRY)))) for ff in (1, 10, 40)},
    electrodes={f"{k[0]}_{k[1]}": v.tolist() for k, v in res_G.items()
                if isinstance(k, tuple)},
    n_even=N_EVEN, n_greedy=res_G["n_greedy"],
    pca={"_".join(map(str, k)): (v.tolist() if hasattr(v, "tolist") else v)
         for k, v in res_D.items()},
    k_pca=K_PCA,
    bad={f"{k[0]}_{k[1]}": (v.tolist() if hasattr(v, "tolist") else v)
         for k, v in res_H.items()},
    k_bad=K_BAD,
    duration=dict(fwhm_ms=FWHM_MS.tolist(), rms_uV=RMS_F.tolist(),
                  trial_s=TRIAL_F,
                  rms_wet=RMS_WET, rms_dry=RMS_DRY,
                  grid=res_F["grid"].tolist(),
                  **{nk: res_F[nk].tolist() for nk in NOISES}),
    runtime_s=time.time() - t0)
NUM_OUT.write_text(json.dumps(numbers, indent=1))
print(f"saved {FIG_OUT}.pdf/.png and {NUM_OUT.name} "
      f"({time.time() - t0:.0f} s)")
