# %% [markdown]
# Decoding information budget paper, Figure 6: code-unrelated activity (H3).
#
# Code of Figure 2 (patch pair, 10 % of E cells); ideal observer. Panels:
#   A  realism: simulated EEG spectra (10-10, average reference) against
#      resting EEG (PhysioNet EEG Motor Movement/Imagery, eyes open, 64 ch)
#   B  realism: correlation between channels against their distance
#   C  background amplitude: total brain noise 5-40 µV (default 15) for
#      LFP, ECoG and EEG 256/64/16, wet and dry
#   D  background structure: correlation length x spectral exponent (EEG 64)
#   E  cognitive noise: the code varies from event to event (amplitude,
#      latency, lapses), one severity kappa for all three; spikes, LFP, ECoG,
#      EEG (decode.cognitive)
#   F  body signals: none; code-unrelated body noise left in; the same,
#      cleaned imperfectly (99 % of each component's power removed);
#      code-related eye signals left in. EEG 64/256 wet, 8/16 dry
#   G  share of the information that comes from the brain against the
#      amplitude of the code-related eye signal
#
# The spike model (decode.spikes) has no background modulation, so spikes
# are left out of C and D.
#
# Results cached in cache/figure6/<section>.pkl (delete to recompute); the
# resting EEG is downloaded once to cache/figure6/eegbci.
# Run from any folder:
#   MPLBACKEND=Agg python papers/decbudget/figure6.py   (from the repository root)
# Output: figures/fig6.pdf (+ png) and figure6_numbers.json, next to this script.

# %%
import json
import pickle
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

from ephysbudget import Params
from ephysbudget.params import ROOT
from ephysbudget.decode import spikes, cognitive as cg
from ephysbudget.decode.observers import fisher, bin_grams
from ephysbudget.sim import codes, intracranial as ic
from ephysbudget.sim.codes import Code
from ephysbudget.sim.model import Model, SensorProblem
from ephysbudget.sim.noise import Component, SpectralNoise

PAPER = ROOT / "papers" / "decbudget"
FIG_OUT = PAPER / "figures" / "fig6"
NUM_OUT = PAPER / "figure6_numbers.json"
CACHE = ROOT / "cache" / "figure6"

RADIUS, SEP0 = 10.0, 20.0                     # Figure 2 code
N_UNITS, N_MUA = 1000, 5
BAND = (1.0, 40.0)                             # RMS / correlation band
N_SUBJ = 30                                    # resting EEG subjects
TARGET_RMS = [5, 7.5, 10, 12.5, 15, 20, 25, 30, 40]   # µV, total brain
L_GRID = [2, 3, 5, 7, 10, 14, 20, 28, 40]     # mm
B_GRID = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5]
KAPPA = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
KAPPA_AT1 = dict(cv=0.5, jitter_s=0.05, lapse=0.25)   # values at kappa = 1
CLEAN_RESID = 0.01                             # power left by cleaning
BODY_AMP = 3.0                                 # µV, eye signal (panel F)
AMPS = np.geomspace(0.1, 10, 13)               # µV (panel G)
EYES = ("blink", "heog")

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
# the same pair as alternatives 1, 2 against no code (alternative 0)
code3 = Code(np.vstack([np.zeros_like(code0.patterns[0]), code0.patterns]),
             "discrete", m.p.code)
EEG = {"eeg256": "gsn256", "eeg64": "10-10", "eeg16": "openbci16"}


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


def d2(prob):
    return float(fisher(prob)[0, 0])


def project(T, prob):
    """The problem seen through the linear map T (k x d)."""
    return SensorProblem([(T @ G, s) for G, s in prob.terms],
                         prob.noise.transform(T.T), prob.weights, prob.array)


def scale_group(prob, group, s):
    """prob with the noise components of one group scaled by s (PSD)."""
    comps = [Component(c.name, c.C, c.psd * s, c.group) if c.group == group
             else c for c in prob.noise.comps]
    return SensorProblem(prob.terms, SpectralNoise(comps), prob.weights,
                         prob.array)


_rec = {}


def recordings():
    """Utah arrays on the two patches, ECoG grid between them; models."""
    if not _rec:
        utah = [ic.utah_array(a, c, ip, name=n)
                for c, n in zip(centers0, ("utahA", "utahB"))]
        grid = ic.ecog_grid(a, cmid0, ip, name="hd256")
        m_lfp = m.intracranial("lfp", utah)
        _rec.update(utah=utah, m_lfp=m_lfp, arr_lfp=m_lfp.array(
            ["utahA", "utahB"]), m_ecog=m.intracranial("ecog", grid))
    return _rec


# %% [markdown]
# ## (A, B) Realism: resting EEG
#
# PhysioNet EEG Motor Movement/Imagery dataset (BCI2000, 64 channels of the
# 10-10 system, 160 Hz), run 1 (eyes open, 1 min) of the first N_SUBJ
# subjects; average reference. Spectra: Welch, 2 s segments, median over
# channels. RMS and correlations: 1-40 Hz (FIR band-pass).

# %%
def run_real():
    import mne
    from mne.datasets import eegbci
    from scipy.signal import welch
    mne.set_log_level("WARNING")
    out = dict(psd=[], rms=[], corr=[])
    for s in range(1, N_SUBJ + 1):
        f_edf = eegbci.load_data(s, runs=[1], path=str(CACHE / "eegbci"),
                                 update_path=False)[0]
        raw = mne.io.read_raw_edf(f_edf, preload=True)
        eegbci.standardize(raw)
        raw.set_montage("standard_1005")
        raw.set_eeg_reference("average")
        x = raw.get_data() * 1e6                              # µV
        fs = raw.info["sfreq"]
        f, P = welch(x, fs=fs, nperseg=int(2 * fs))
        xb = mne.filter.filter_data(x, fs, *BAND)
        out["psd"].append(np.median(P, 0))
        out["rms"].append(float(np.median(xb.std(1))))
        out["corr"].append(np.corrcoef(xb))
    pos = raw.get_montage().get_positions()["ch_pos"]
    out.update(f=f, names=raw.ch_names,
               pos=1e3 * np.array([pos[c] for c in raw.ch_names]))
    for k in ("psd", "corr"):
        out[k] = np.array(out[k])
    out["rms"] = np.array(out["rms"])
    return out


def sim_channels(prob):
    """Per-channel density (µV^2/Hz), RMS and correlation (BAND) of the
    noise of a problem, average reference."""
    Q = prob.array.basis
    dens = 0
    Cb = 0
    for c in prob.noise.comps:
        Cch = Q @ c.C @ Q.T
        dens = dens + np.real(np.outer(np.diag(Cch), c.psd))
        Cb = Cb + np.real(g.band_variance(c.psd, BAND) * Cch)
    sd = np.sqrt(np.diag(Cb))
    return dict(density=np.median(dens, 0) * 2 / g.fs, rms=float(
        np.median(sd)), corr=Cb / np.outer(sd, sd))


def run_sim_real():
    arr = m.array("10-10")
    out = {k: sim_channels(m.problem(st, code0, arr))
           for k, st in (("noise", "noise"), ("body", "body"))}
    out["pos"] = m.eeg.master.pos[arr.idx]
    out["f"] = g.f
    return out


res_real = cached("AB_real", run_real)
res_simr = cached("AB_sim", run_sim_real)

# %% [markdown]
# ## (C) Background amplitude
#
# The background PSD is scaled so that the total brain noise (background +
# whole-cortex shot noise) on GSN-256 (average reference, 1-40 Hz) has the
# target RMS; the same scale applies at the intracranial contacts.

# %%
def run_C():
    shot = m.brain.calib["shot_rms_uV"]
    tgt0 = m.p.background.target_rms_uV
    scale = [(t ** 2 - shot ** 2) / (tgt0 ** 2 - shot ** 2)
             for t in TARGET_RMS]
    rec = recordings()
    probs = {"lfp": rec["m_lfp"].problem("noise", code0, rec["arr_lfp"]),
             "ecog": rec["m_ecog"].problem("noise", code0)}
    for k, lay in EEG.items():
        probs[k] = m.problem("noise", code0, lay)
        probs[k + "d"] = m_dry.problem("noise", code0, lay)
    out = dict(scale=scale, shot_rms=shot)
    for k, pr in probs.items():
        out[k] = np.array([d2(scale_group(pr, "bg", s)) for s in scale])
        print(f"  C {k} done ({time.time() - t0:.0f} s)", flush=True)
    return out


res_C = cached("C_amplitude", run_C)

# %% [markdown]
# ## (D) Background correlation length x spectral exponent (EEG 64)
#
# A new background model per cell, recalibrated to 15 µV (~12 s each).

# %%
def run_D():
    out = np.full((len(B_GRID), len(L_GRID)), np.nan)
    for j, L in enumerate(L_GRID):
        for i, b in enumerate(B_GRID):
            m2 = m.with_(background=dict(length_mm=L, exponent=b))
            out[i, j] = d2(m2.problem("noise", code0, "10-10"))
        print(f"  D L {L} done ({time.time() - t0:.0f} s)", flush=True)
    return out


res_D = cached("D_structure", run_D)

# %% [markdown]
# ## (E) Cognitive noise
#
# At severity kappa: gain CV 0.5 kappa, latency jitter SD 50 kappa ms,
# lapses 25 kappa %. Ideal observer and linear decoder of the time-locked
# data, accuracy-equivalent d'^2 (decode.cognitive; Monte Carlo, the same
# random numbers at every kappa). Also each factor alone at kappa = 0.1.

# %%
def grams():
    rec = recordings()
    units = spikes.mua_units(m, code3, [u.pos for u in rec["utah"]],
                             N_UNITS, N_MUA, seed=3)
    out = {"spikes": spikes.mua_bin_grams(m, code3, units)}
    out["lfp"] = bin_grams(rec["m_lfp"].problem("noise", code3,
                                                rec["arr_lfp"]))
    out["ecog"] = bin_grams(rec["m_ecog"].problem("noise", code3))
    for k, lay in EEG.items():
        out[k] = bin_grams(m.problem("noise", code3, lay))
    return {k: cg.trim_bins(G, g.f[b], 1e-9) for k, (G, b) in out.items()}


def run_E():
    c = np.array([1.0, -1.0])
    out = {}
    for k, (G, f) in grams().items():
        F0 = float(c @ np.real(G.sum(0)) @ c)
        n_mc = 1_000_000 if F0 < 2 else 200_000
        r = [cg.accuracy_d2(G, f, cg.CognitiveNoise.at(kp, **KAPPA_AT1),
                            n_mc=n_mc, seed=1) for kp in KAPPA]
        sep = {name: cg.accuracy_d2(G, f, cg.CognitiveNoise(**{name: 0.1 *
                                    KAPPA_AT1[name]}), n_mc=n_mc, seed=1)
               for name in KAPPA_AT1}
        out[k] = dict(fisher=F0, n_bins=len(f), f_max=float(f.max()),
                      ideal=np.array([x["ideal"] for x in r]),
                      linear=np.array([x["linear"] for x in r]),
                      separate=sep)
        print(f"  E {k} done ({time.time() - t0:.0f} s)", flush=True)
    return out


res_E = cached("E_cognitive", run_E)

# %% [markdown]
# ## (F, G) Body signals
#
# Imperfect cleaning: each body topography t_i is replaced by a template
# t_i + e_i (e_i random, orthogonal to t_i, |e_i|^2 = r/(1-r) |t_i|^2) and the
# span of the templates is projected out, which leaves a fraction ~r of each
# component's power (r = CLEAN_RESID). Code-related eye signal: blink and
# horizontal EOG with the code's time course, 0 in state A and BODY_AMP µV
# (at the component's peak electrode) in state B.

# %%
BODY_SETUPS = [("eeg256", "256 wet", "gsn256", m),
               ("eeg64", "64 wet", "10-10", m),
               ("eeg16d", "16 dry", "openbci16", m_dry),
               ("eeg8d", "8 dry", "openbci8", m_dry)]


def imperfect_cleaning(arr, body, resid=CLEAN_RESID, seed=0):
    T = body.T(arr, list(body.bp.cleaning))
    rng = np.random.default_rng(seed)
    eps = np.sqrt(resid / (1 - resid))
    That = []
    for t in T.T:
        e = rng.standard_normal(len(t))
        e -= t * (e @ t) / (t @ t)
        That.append(t + eps * e * np.linalg.norm(t) / np.linalg.norm(e))
    U, s, _ = np.linalg.svd(np.array(That).T, full_matrices=True)
    B = U[:, int((s > s.max() * 1e-10).sum()):]
    left = [float(np.linalg.norm(B.T @ t) ** 2 / (t @ t)) for t in T.T]
    return B, left


def eyes(amp):
    return code0.with_body(**{n: [0.0, amp] for n in EYES})


def run_FG():
    out = {}
    for key, _, lay, mm in BODY_SETUPS:
        arr = mm.array(lay)
        raw = mm.problem("body", code0, arr)
        B, left = imperfect_cleaning(arr, mm.body)
        r = dict(none=d2(mm.problem("noise", code0, arr)), raw=d2(raw),
                 clean_perfect=d2(mm.problem("ceil", code0, arr)),
                 clean=d2(project(B.T, raw)), resid=left,
                 signal=d2(mm.problem("body", eyes(BODY_AMP), arr)),
                 sweep=np.array([d2(mm.problem("body", eyes(x), arr))
                                 for x in AMPS]))
        out[key] = r
        print(f"  F/G {key} done ({time.time() - t0:.0f} s)", flush=True)
    return out


res_FG = cached("FG_body", run_FG)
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
C_LFP, C_ECOG = "#257de0", "#f47230"
C_EEG = {"eeg16": "#4fc9ac", "eeg64": "#00957a", "eeg256": "#00594a"}
C_8 = "0.45"
SETUPS = [("spikes", "Spikes (1000 units)", "k", "*"),     # as Figure 3
          ("lfp", "LFP (2 Utah)", C_LFP, "o"),
          ("ecog", "ECoG (256)", C_ECOG, "D"),
          ("eeg256", "EEG 256", C_EEG["eeg256"], "o"),
          ("eeg64", "EEG 64", C_EEG["eeg64"], "s"),
          ("eeg16", "EEG 16", C_EEG["eeg16"], "^")]
MS = 2.4

fig = plt.figure(figsize=(7.2, 7.4))
gs = fig.add_gridspec(3, 3, wspace=0.5, hspace=0.62, left=0.07, right=0.97,
                      top=0.95, bottom=0.06)
ax = {"A": fig.add_subplot(gs[0, 0]), "B": fig.add_subplot(gs[0, 1]),
      "C": fig.add_subplot(gs[0, 2]), "D": fig.add_subplot(gs[1, 0]),
      "E": fig.add_subplot(gs[1, 1:]), "F": fig.add_subplot(gs[2, :2]),
      "G": fig.add_subplot(gs[2, 2])}
for k, axx in ax.items():
    x0 = -0.14 if k in "EF" else -0.3
    axx.text(x0, 1.06, f"({k})", transform=axx.transAxes, fontsize=8,
             weight="bold", va="bottom")
C_REAL, C_SIM = "0.2", C_EEG["eeg64"]

# (A) spectra
axx, rr, rs = ax["A"], res_real, res_simr
sel = (rr["f"] >= 1) & (rr["f"] <= 45)
q25, q50, q75 = np.percentile(rr["psd"][:, sel], [25, 50, 75], axis=0)
axx.fill_between(rr["f"][sel], np.sqrt(q25), np.sqrt(q75), color="0.85",
                 lw=0)
axx.plot(rr["f"][sel], np.sqrt(q50), c=C_REAL, lw=1.0,
         label=f"resting EEG ({N_SUBJ} people)")
ss = (rs["f"] >= 1) & (rs["f"] <= 45)
axx.plot(rs["f"][ss], np.sqrt(rs["noise"]["density"][ss]), c=C_SIM, lw=1.0,
         label="simulated")
axx.plot(rs["f"][ss], np.sqrt(rs["body"]["density"][ss]), c=C_SIM, lw=1.0,
         ls="--", label="simulated + body noise")
axx.set(xscale="log", yscale="log", xlabel="frequency (Hz)",
        ylabel="amplitude (µV/√Hz)", title="Spectra (EEG 64)")
axx.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
axx.legend(loc="lower left")

# (B) correlation against distance
axx = ax["B"]
edges = np.arange(0, 221, 20)
mid = (edges[1:] + edges[:-1]) / 2


def by_distance(C, pos):
    D = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    iu = np.triu_indices(len(pos), 1)
    d, c = D[iu], C[iu]
    return np.array([np.median(c[(d >= lo) & (d < hi)]) if
                     ((d >= lo) & (d < hi)).any() else np.nan
                     for lo, hi in zip(edges[:-1], edges[1:])])


emp = np.array([by_distance(C, rr["pos"]) for C in rr["corr"]])
q25, q50, q75 = np.nanpercentile(emp, [25, 50, 75], axis=0)
axx.fill_between(mid, q25, q75, color="0.85", lw=0)
axx.plot(mid, q50, c=C_REAL, lw=1.0, marker="o", ms=MS, label="resting EEG")
for k, ls, mk in (("noise", "-", "s"), ("body", "--", "D")):
    axx.plot(mid, by_distance(rs[k]["corr"], rs["pos"]), c=C_SIM, lw=1.0,
             ls=ls, marker=mk, ms=MS,
             label="simulated" + (" + body noise" if k == "body" else ""))
axx.axhline(0, c="0.7", lw=0.5, zorder=0)
axx.set(xlabel="distance between electrodes (mm)",
        ylabel="correlation (1–40 Hz)", title="Spatial correlation",
        ylim=(-0.6, 1))
axx.legend(loc="upper right")

# (C) background amplitude
axx, rc = ax["C"], res_C
for k, lab, col, ls, mk in (("lfp", "LFP", C_LFP, "-", "^"),
                            ("ecog", "ECoG", C_ECOG, "-", "^"),
                            ("eeg256", "EEG 256", C_EEG["eeg256"], "-", "o"),
                            ("eeg64", "EEG 64", C_EEG["eeg64"], "-", "o"),
                            ("eeg16", "EEG 16", C_EEG["eeg16"], "-", "o"),
                            ("eeg256d", None, C_EEG["eeg256"], "--", "s"),
                            ("eeg64d", None, C_EEG["eeg64"], "--", "s"),
                            ("eeg16d", None, C_EEG["eeg16"], "--", "s")):
    axx.plot(TARGET_RMS, rc[k], c=col, ls=ls, marker=mk, ms=MS, lw=1.0,
             label=lab)
axx.plot([], [], c="0.3", ls="-", marker="o", ms=MS, label="wet")
axx.plot([], [], c="0.3", ls="--", marker="s", ms=MS, label="dry")
axx.axvline(m.p.background.target_rms_uV, c="0.75", lw=0.6, zorder=0)
axx.set(xscale="log", yscale="log", xlabel="brain noise (µV RMS, 1–40 Hz)",
        ylabel="d′² per event", title="Background amplitude",
        ylim=(3e-3, 1e4))
axx.set_xticks([5, 10, 20, 40], ["5", "10", "20", "40"])
axx.set_xticks([], minor=True)
axx.legend(loc="upper right", ncol=3, handlelength=1.8, columnspacing=0.6,
           fontsize=5)


# (D) correlation length x exponent
def edges_of(c, log=False):
    c = np.log(c) if log else np.asarray(c, float)
    e = np.concatenate([[c[0] - (c[1] - c[0]) / 2], (c[1:] + c[:-1]) / 2,
                        [c[-1] + (c[-1] - c[-2]) / 2]])
    return np.exp(e) if log else e


axx = ax["D"]
Lg = np.log10(res_D)
pm = axx.pcolormesh(edges_of(L_GRID, True), edges_of(B_GRID), Lg,
                    cmap="Blues", vmin=np.log10(0.05), vmax=np.log10(1),
                    rasterized=True)
lev = [x for x in (0.15, 0.2, 0.3, 0.4, 0.5)
       if res_D.min() < x < res_D.max()]
cs = axx.contour(L_GRID, B_GRID, Lg, levels=np.log10(lev), colors="0.25",
                 linewidths=0.5)
axx.clabel(cs, fmt=lambda v: f"{10 ** v:.2g}", fontsize=4.5)
axx.plot(m.p.background.length_mm, m.p.background.exponent, "o", ms=4,
         mfc="w", mec="k", mew=0.8)
axx.set(xscale="log", xlabel="correlation length (mm)",
        ylabel="spectral exponent β", title="Background structure (EEG 64)")
axx.set_xticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"])
axx.set_xticks([], minor=True)
cb = fig.colorbar(pm, ax=axx, fraction=0.07, pad=0.03)
tk = [0.05, 0.1, 0.2, 0.5, 1]
cb.set_ticks(np.log10(tk), labels=[f"{v:g}" for v in tk])
cb.ax.tick_params(labelsize=5)
cb.ax.set_title("d′²", fontsize=6, pad=3)

# (E) cognitive noise; kappa = 0 at the left
axx, re_ = ax["E"], res_E
X0 = 4e-4
for k, lab, col, mk in SETUPS:
    r = re_[k]
    axx.plot(KAPPA, r["ideal"], c=col, marker=mk, ms=MS + 0.6, lw=1.0,
             label=lab)
    axx.plot([X0 / 1.3, X0 * 1.3], [r["fisher"]] * 2, c=col, lw=1.0,
             clip_on=False)
    axx.plot(X0, r["fisher"], c=col, marker=mk, ms=MS + 0.6, clip_on=False)
axx.axvline(7e-4, c="0.8", lw=0.5, zorder=0)
axx.set(xscale="log", yscale="log", xlim=(2.8e-4, 1.2),
        xlabel="severity of cognitive noise κ", ylabel="d′² per event",
        title="Cognitive noise: the code varies between events")
axx.set_xticks([X0, 1e-3, 1e-2, 1e-1, 1], ["0", "0.001", "0.01", "0.1",
                                           "1"])
axx.set_xticks([], minor=True)
axx.text(0.99, 0.98, "κ = 0.1: amplitude CV 5 %, latency SD 5 ms, "
         "2.5 % lapses", transform=axx.transAxes, ha="right", va="top",
         fontsize=5.5, color="0.35")
axx.legend(loc="center", bbox_to_anchor=(0.55, 0.57), ncol=3,
           handlelength=1.8)

# (F) body signals: four cases per setup
axx, rb = ax["F"], res_FG
CASES = [("none", "no body signals", "0.8"),
         ("raw", "body noise, not cleaned", "#8a6fd1"),
         ("clean", "body noise, 99% cleaned", "#c2a14a"),
         ("signal", f"code-related eye signal ({BODY_AMP:g} µV), "
          "not cleaned", "#ec4647")]
x = np.arange(len(BODY_SETUPS))
wb = 0.2
for i, (ck, clab, col) in enumerate(CASES):
    y = np.array([rb[k][ck] for k, *_ in BODY_SETUPS])
    xs = x + (i - 1.5) * wb
    axx.bar(xs, y, width=wb * 0.92, color=col, label=clab)
    for xi, yi in zip(xs, y):
        axx.text(xi, yi * 1.12, f"{yi:.2g}", ha="center", va="bottom",
                 fontsize=4.6)
# brain part of the last case (= the uncleaned case without eye signal)
y_raw = np.array([rb[k]["raw"] for k, *_ in BODY_SETUPS])
axx.bar(x + 1.5 * wb, y_raw, width=wb * 0.92, fill=False, hatch="////",
        edgecolor="w", lw=0)
axx.bar([0], [np.nan], color=CASES[-1][2], hatch="////", edgecolor="w",
        lw=0, label="    of which from the brain")
axx.set_xticks(x, [lab for _, lab, *_ in BODY_SETUPS])
axx.set(yscale="log", ylabel="d′² per event", title="Body signals",
        ylim=(3e-4, 40), xlim=(-0.55, len(x) - 0.45))
axx.legend(loc="upper right", fontsize=5.3)

# (G) brain share against the eye signal's amplitude
axx = ax["G"]
for (k, lab, _, _), col, ls, mk in zip(
        BODY_SETUPS, [C_EEG["eeg256"], C_EEG["eeg64"], C_EEG["eeg16"], C_8],
        ["-", "-", "--", "--"], ["o", "o", "s", "s"]):
    axx.plot(AMPS, rb[k]["raw"] / rb[k]["sweep"], c=col, ls=ls, marker=mk,
             ms=MS, lw=1.0, label=lab)
axx.axhline(1, c="0.7", lw=0.5, zorder=0)
axx.axvline(BODY_AMP, c="0.8", lw=0.5, zorder=0)
axx.set(xscale="log", xlabel="code-related eye signal (µV)",
        ylabel="share of d′² from the brain", title="Brain or eyes?",
        ylim=(0, None))
axx.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
axx.set_xticks([], minor=True)
axx.legend(loc="lower left")

fig.savefig(FIG_OUT.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(FIG_OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")

# %% numbers for the text


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


numbers = dict(
    real=dict(rms_median=float(np.median(rr["rms"])),
              rms_iqr=np.percentile(rr["rms"], [25, 75]).tolist(),
              corr_by_distance=dict(mid=mid, median=np.nanmedian(emp, 0))),
    sim=dict(rms_noise=rs["noise"]["rms"], rms_body=rs["body"]["rms"],
             corr_noise=by_distance(rs["noise"]["corr"], rs["pos"]),
             corr_body=by_distance(rs["body"]["corr"], rs["pos"])),
    amplitude=dict(target_rms=TARGET_RMS, **res_C),
    structure=dict(L=L_GRID, beta=B_GRID, d2=res_D),
    cognitive=dict(kappa=KAPPA, at1=KAPPA_AT1, **res_E),
    body=dict(amp=BODY_AMP, amps=AMPS, eyes=EYES, resid=CLEAN_RESID,
              **res_FG),
    runtime_s=time.time() - t0)
NUM_OUT.write_text(json.dumps(jsonable(numbers), indent=1))
print(f"saved {FIG_OUT}.pdf/.png and {NUM_OUT.name} "
      f"({time.time() - t0:.0f} s)")
