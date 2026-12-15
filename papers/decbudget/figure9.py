# %% [markdown]
# Decoding information budget paper, Figure 9: decoders pooled across
# people (H5, complements Figure 8).
#
# Simulated people (sim/subjects.py) differ from the template in up to three
# ways, drawn independently per person:
#   cap placement        the cap is rotated about each head axis (SD CAP_SD)
#   skull conductivity   log-normal around the template (SD COND_SD in log)
#   code location        the code moves along the cortex (SD CODE_SD per
#                        axis of a 3D displacement)
# The brain (kernels, background amplitude) and the code itself are the
# template's. The same random draws are used in every set of people, so the
# sets differ only in which differences are switched on.
#
# Decoders (unlimited training data, observers.alpha_gen), applied to a new
# person without labelled data from them:
#   pooled     LDA on the data of n_train other people (n_train = 1: the
#              decoder of one other person, as in Figure 8)
# (figure9_numbers.json also records alpha_gen's 'adapted' variant, which
# the paper does not use.)
# α_gen = mean signed d'^2 of the decoder / mean d'^2 of each person's own
# ideal observer; a decoder calibrated on the new person has
# α_gen = 1.
#
# Code of Figure 2; setups EEG 64 wet, 8 dry optimal, 8 dry common (as in
# Figures 7 and 8). No body signals, no cognitive noise.
#
# Panels:
#   A  α_gen by source of difference (pooled over N_SUBJ - 1 people), with
#      the one-to-one decoder as markers
#   B  α_gen against cap placement error (median electrode displacement),
#      pooled and one other person
#   C  α_gen against the number of people the decoder is pooled over (all
#      three differences; 1 = one other person)
#
# Each person's forward model is built once and cached in cache/ (about
# 25 s per person, 75 s with a new skull conductivity; about 75 min for all
# sets). Results cached in cache/figure9/<section>.pkl (delete to
# recompute). Run from any folder:
#   MPLBACKEND=Agg python papers/decbudget/figure9.py   (from the repository root)
# Output: figures/fig9.pdf (+ png) and figure9_numbers.json, next to this script.

# %%
import json
import pickle
import time

import numpy as np
import matplotlib.pyplot as plt

from ephysbudget import Params
from ephysbudget.params import ROOT, SubjectParams
from ephysbudget.decode.observers import alpha_gen
from ephysbudget.sim import codes, intracranial as ic
from ephysbudget.sim.model import Model
from ephysbudget.sim.subjects import make_subjects, subject_problems

PAPER = ROOT / "papers" / "decbudget"
FIG_OUT = PAPER / "figures" / "fig9"
NUM_OUT = PAPER / "figure9_numbers.json"
CACHE = ROOT / "cache" / "figure9"

RADIUS, SEP0 = 10.0, 20.0                      # Figure 2 code
N_SUBJ = 16
CAP_SD, COND_SD, CODE_SD = 3.0, 0.2, 5.0       # deg, log, mm
CAP_SWEEP = [1.0, 2.0, 3.0, 5.0, 8.0]          # deg
N_TRAIN = [1, 2, 4, 8, N_SUBJ - 1]
N_DRAWS = 20

t0 = time.time()
p = Params()
p.sim.n_jobs = 8
m = Model(p)
m_dry = m.with_(instrument=dict(electrode="dry"))
a = m.anat
centers0 = ic.exposed_pairs(a, SEP0, n=1, seed=0)[0]
code0 = codes.patch_set(a, centers0, RADIUS, params=m.p.code)
arr256 = m.array("gsn256")
# electrode order of Figure 3I: run figure3.py first (section GHI)
ghi = pickle.loads((ROOT / "cache" / "figure3" /
                    "GHI_electrodes.pkl").read_bytes())
OPT8 = [str(arr256.labels[i]) for i in ghi["greedy"][:8]]
# same GSN electrodes in every person (a misplaced cap moves them)
SETUPS = {"eeg64": (m, [str(x) for x in m.array("10-10").labels],
                    "EEG 64 wet"),
          "opt8": (m_dry, OPT8, "EEG 8 dry, optimal"),
          "com8": (m_dry, [str(x) for x in m_dry.array("openbci8").labels],
                   "EEG 8 dry, common")}

SETS = {"code": (0, 0, CODE_SD), "cap": (CAP_SD, 0, 0),
        "cond": (0, COND_SD, 0), "all": (CAP_SD, COND_SD, CODE_SD),
        **{f"cap{s:g}": (s, 0, 0) for s in CAP_SWEEP if s != CAP_SD}}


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


def people(key):
    cap, cond, code = SETS[key]
    return make_subjects(m, SubjectParams(
        n_subjects=N_SUBJ, cap_rotation_sd_deg=cap, skull_cond_sd_log=cond,
        code_shift_sd_mm=code))


def electrode_shift(subs, labels):
    """Mean displacement (mm) of the electrodes per person."""
    p0 = m.eeg.master.pos[m.array(labels).idx]
    return [float(np.linalg.norm(
        s.eeg.master.pos[m.for_subject(s.eeg).array(labels).idx] - p0,
        axis=1).mean()) for s in subs]


def code_shift(subs):
    """Mean distance (mm) the two patch centres moved per person."""
    out = []
    for s in subs:
        if not np.any(s.displacement_mm):
            out.append(0.0)
            continue
        c1 = code0.relocated(a, s.displacement_mm).meta["centers"]
        out.append(float(np.mean([np.linalg.norm(a.pos[i] - a.pos[j])
                                  for i, j in zip(centers0, c1)])))
    return out


def run_set(key):
    subs = people(key)
    out = dict(electrode_mm={k: electrode_shift(subs, lab)
                             for k, (_, lab, _) in SETUPS.items()},
               code_mm=code_shift(subs),
               skull=[s.skull_conductivity for s in subs], res={})
    n_tr = N_TRAIN if key == "all" else [1, N_SUBJ - 1]
    for k, (mod, lab, _) in SETUPS.items():
        probs, means = subject_problems(mod, code0, subs, lab, stage="noise")
        out["res"][k] = {n: alpha_gen(probs, means, n_train=n,
                                      n_draws=N_DRAWS, seed=n)
                         for n in n_tr}
    print(f"  set {key} done ({time.time() - t0:.0f} s)", flush=True)
    return out


R = {key: cached(key, lambda key=key: run_set(key)) for key in SETS}
print(f"all sections done ({time.time() - t0:.0f} s)", flush=True)


def ag(key, k, n=N_SUBJ - 1, variant="zero_shot"):
    return R[key]["res"][k][n][variant]


# %% [markdown]
# ## Figure

# %%
plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 7,
                     "axes.labelsize": 6.5, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.fontsize": 5.5, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})
STY = {"eeg64": dict(c="#00957a", marker="o", ls="-"),
       "opt8": dict(c="0.45", marker="s", ls="--"),
       "com8": dict(c="0.68", marker="D", ls=":")}
BAR = {"eeg64": dict(color="#00957a"), "opt8": dict(color="0.55"),
       "com8": dict(color="0.82", edgecolor="0.45", lw=0.5)}
MS = 2.6

fig = plt.figure(figsize=(7.2, 2.5))
gs = fig.add_gridspec(1, 3, wspace=0.36, left=0.06, right=0.98, top=0.86,
                      bottom=0.2, width_ratios=[1.25, 1, 1])
ax = {k: fig.add_subplot(gs[0, i]) for i, k in enumerate("ABC")}
for k, axx in ax.items():
    axx.text(-0.2 if k != "A" else -0.16, 1.06, f"({k})",
             transform=axx.transAxes, fontsize=8, weight="bold",
             va="bottom")

# (A) by source
el_cap = np.median(R["cap"]["electrode_mm"]["eeg64"])
co_mm = np.median(R["code"]["code_mm"])
groups = [("cap", f"cap placement\n(≈{el_cap:.0f} mm)"),
          ("cond", f"skull\nconductivity\n(±{100 * COND_SD:.0f}%)"),
          ("code", f"code location\n(≈{co_mm:.0f} mm)"),
          ("all", "all three")]
wbar = 0.26
for gi, (key, _) in enumerate(groups):
    for si, k in enumerate(SETUPS):
        x = gi + (si - 1) * wbar
        ax["A"].bar(x, ag(key, k), wbar * 0.9, **BAR[k],
                    label=SETUPS[k][2] if gi == 0 else None)
        ax["A"].plot(x, ag(key, k, 1), marker="_", c="k", ms=5, mew=1.0,
                     ls="none", label="one other person" if
                     gi == 0 and si == 0 else None)
ax["A"].set_xticks(range(len(groups)), [g[1] for g in groups], fontsize=5.5)
ax["A"].axhline(1, c="0.7", lw=0.5, zorder=0)
ax["A"].set_yticks(np.arange(0, 1.01, 0.2))
ax["A"].set(ylim=(0, 1.38), ylabel=r"$\alpha_{\mathrm{gen}}$ (decoder / own ideal)",
            title=f"Decoder pooled over {N_SUBJ - 1} people")
h, lab = ax["A"].get_legend_handles_labels()
order = [lab.index(x) for x in
         [SETUPS[k][2] for k in SETUPS] + ["one other person"]]
ax["A"].legend([h[i] for i in order], [lab[i] for i in order], ncol=2,
               loc="upper center", fontsize=5.0, columnspacing=0.8,
               handlelength=1.4)

# (B) cap placement error: pooled (solid) and one other person (dashed)
caps = sorted(CAP_SWEEP)
ckey = {s: "cap" if s == CAP_SD else f"cap{s:g}" for s in caps}
for k in SETUPS:
    xs = [0] + [np.median(R[ckey[s]]["electrode_mm"][k]) for s in caps]
    st = dict(STY[k], ls="-", ms=MS, lw=1.0)
    ax["B"].plot(xs, [1] + [ag(ckey[s], k) for s in caps], **st)
    ax["B"].plot(xs, [1] + [ag(ckey[s], k, 1) for s in caps],
                 c=st["c"], ls="--", lw=0.8, marker=st["marker"], ms=MS,
                 mfc="w", mew=0.6)
ax["B"].set(ylim=(0, 1.05), xlim=(-0.5, None),
            xlabel="cap placement error (mm, median per electrode)",
            ylabel=r"$\alpha_{\mathrm{gen}}$", title="Cap placement")
from matplotlib.lines import Line2D                          # noqa: E402
ax["B"].legend([Line2D([], [], c="0.3", lw=1.0, marker="o", ms=MS),
                Line2D([], [], c="0.3", ls="--", lw=0.8, marker="o", ms=MS,
                       mfc="w", mew=0.6)],
               [f"pooled over {N_SUBJ - 1} people", "one other person"],
               loc="lower left", fontsize=5.3)

# (C) number of people pooled (all three differences)
for k in SETUPS:
    st = dict(STY[k], ls="-", ms=MS, lw=1.0)
    ax["C"].plot(N_TRAIN, [ag("all", k, n) for n in N_TRAIN],
                 label=SETUPS[k][2], **st)
ax["C"].legend(loc="lower right", fontsize=5.3)
ax["C"].set(xscale="log", ylim=(0, 1.05),
            xlabel="people in the training data", ylabel=r"$\alpha_{\mathrm{gen}}$",
            title="All three differences")
ax["C"].set_xticks(N_TRAIN, [str(n) for n in N_TRAIN])
ax["C"].minorticks_off()

fig.savefig(FIG_OUT.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(FIG_OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")

# %% numbers for the text
numbers = dict(
    n_subjects=N_SUBJ, cap_sd_deg=CAP_SD, cond_sd_log=COND_SD,
    code_sd_mm=CODE_SD, n_train=N_TRAIN, n_draws=N_DRAWS,
    sets={key: dict(
        sd=SETS[key],
        electrode_mm_median={k: float(np.median(v)) for k, v in
                             R[key]["electrode_mm"].items()},
        code_mm_median=float(np.median(R[key]["code_mm"])),
        skull_range=[float(min(R[key]["skull"])),
                     float(max(R[key]["skull"]))],
        **{k: {str(n): dict(zero_shot=r["zero_shot"],
                            adapted=r["adapted"],
                            frac_below_half=float(np.mean(
                                r["d2_zero_shot"] < 0.5 * r["ideal"])),
                            ideal_range=[float(r["ideal"].min()),
                                         float(r["ideal"].max())])
               for n, r in R[key]["res"][k].items()}
           for k in SETUPS})
        for key in SETS},
    runtime_s=time.time() - t0)
NUM_OUT.write_text(json.dumps(numbers, indent=1))
print(f"saved {FIG_OUT}.pdf/.png and {NUM_OUT.name} "
      f"({time.time() - t0:.0f} s)")
