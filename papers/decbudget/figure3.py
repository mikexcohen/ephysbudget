# %% [markdown]
# Decoding information budget paper, Figure 3: physics (H1).
#
# How much of the loss from neurons to electrodes is set by physics alone
# (pooling into currents, volume conduction, cancellation, electrode
# sampling), and what can and cannot recover it?
#
# Panels (4 rows x 3):
#   A  separation sweep: d'^2 per event vs patch separation (5-50 mm) for
#      spikes (1000 MUA units at the Utah contacts), LFP (2 Utah), ECoG
#      (256), EEG 16/64/256; median over placements + each placement
#   B  participation: % of E cells coding (solid), I cells only (dashed),
#      E and I together (dotted); Figure 2 placement (20 mm)
#   C  extent vs intensity: one patch vs rest, radius 3-30 mm, with the
#      number of coding neurons fixed (p_E scaled; solid) or the fraction
#      fixed at 10 % (dashed); Figure 4 (figure4.py) expands it into
#      radius x fraction maps
#   D  the central sulcus in axial section: wall patches A/B, mean dipole
#      directions, Utah arrays and ECoG grid on the crowns, skull and scalp
#   E  the sulcus, per setup: wall A vs wall B, both walls vs rest, one wall
#      vs rest (6 pairs along the sulcus); spikes recorded from the crowns
#      (Utah) and, hypothetically, from the walls
#   F  depth and alignment, EEG 256: one patch vs rest (r = 5 mm) at every
#      ROI vertex; d'^2 vs depth below the envelope, colour = alignment of
#      the patch's normals (|Σ A w n| / Σ A w)
#   G  five 16-electrode sets on the A - B topography: optimal (greedy),
#      near the code, standard (openbci16), anterior line (AFz), posterior
#      line (Pz)
#   H  d'^2 of those sets, random 16-electrode sets, and EEG 64 / 256
#   I  d'^2 vs number of electrodes: greedy-optimal, nearest to the code,
#      evenly spread, standard montages
#   J  "super-resolution": A - B topographies (window means) of the real
#      256, the measured 64 and 16, and ZUNA1.1's 256 inferred from each
#   K  information: ideal observer (all data) and LDA (window means) on the
#      measured 16 / 64, ZUNA's 256 from each, and the real 256. The code
#      here is stronger (30 % of E cells) so the empirical values are
#      precise.
#   L  the budget from ℑ to the electrodes for practical setups (wet / dry
#      EEG at 4-256 channels, ECoG, LFP): where each loses its information
#
# Conventions (as Figure 2): d'^2 per event; dashed gray line at d'^2 = 4
# ("d' = 2 in one event"); EEG at stage 'noise' (wet unless 'dry', no body
# signals); ECoG and LFP with the intracranial preset; default rate code
# (10 % E, +5 sp/s, 80 ms profile, 10 ms jitter, one event per second).
#
# Results of each section are cached in cache/figure3/<section>.pkl (delete
# a file to recompute that section). First run: hours (an ECoG grid and two
# Utah arrays per placement); afterwards a few minutes.
#
# Run from any folder:
#   MPLBACKEND=Agg python papers/decbudget/figure3.py   (from the repository root)
# Output: figures/fig3.pdf (+ png) and figure3_numbers.json, next to this script.

# %%
import json
import os
import pickle
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.stats import norm

from ephysbudget import Params, viz
from ephysbudget.params import ROOT
from ephysbudget.decode import spikes, superres
from ephysbudget.decode.budget import budget
from ephysbudget.decode.observers import fisher
from ephysbudget.sim import codes, intracranial as ic
from ephysbudget.sim.arrays import ref_free_basis, _standard_positions, \
    _directions
from ephysbudget.sim.codes import Code
from ephysbudget.sim.model import Model, SensorProblem

PAPER = ROOT / "papers" / "decbudget"
FIG_OUT = PAPER / "figures" / "fig3"
NUM_OUT = PAPER / "figure3_numbers.json"
CACHE = ROOT / "cache" / "figure3"

RADIUS, SEP0 = 10.0, 20.0           # Figure 2 code
SEPS = [5, 10, 15, 20, 25, 30, 40, 50]
N_PLACE = 6                         # placements per separation (A)
PCT = [1, 2, 5, 10, 20, 50, 100]    # % of a population coding (B)
EXTENT_R = [3, 5, 7.5, 10, 15, 20, 25, 30]   # patch radius (C)
R_SULC, N_SULC = 5.0, 6             # sulcal wall patches (D, E)
R_DEPTH = 5.0                       # patch radius for the depth scatter (F)
N_UNITS, N_MUA = 1000, 5            # recorded spikes
K_MAX, N_RANDOM = 64, 300           # electrode selection (G-I)
SR_PE = 0.3                         # super-resolution code: 30 % of E cells
SR_EVENTS_PER_CLASS = 1200          # events (1 s) per class; LDA half/half
SR_FILE_EVENTS = 60                 # events per simulated recording
SR_BATCH = 10                       # recordings per ZUNA call (cached)
SR_STEPS = 2                        # ZUNA diffusion steps (default 50; 2 fits as well)
SR_WIN = (0.35, 0.65)               # LDA feature window (s)
STAGES = ("neur", "dip", "bg", "proj", "chan", "noise")

# FIG3_QUICK=1: tiny settings to test the script end to end (own cache,
# output in the cache folder, not in the paper)
QUICK = os.environ.get("FIG3_QUICK") == "1"
if QUICK:
    SEPS, N_PLACE, PCT, EXTENT_R, N_SULC = [20], 1, [10, 100], [5, 10], 1
    K_MAX, N_RANDOM, SR_EVENTS_PER_CLASS, SR_FILE_EVENTS = 6, 10, 6, 6
    SR_STEPS = 2
    CACHE = ROOT / "cache" / "figure3_quick"
    FIG_OUT, NUM_OUT = CACHE / "fig3", CACHE / "figure3_numbers.json"

EEG = {"eeg16": "openbci16", "eeg64": "10-10", "eeg256": "gsn256"}
# colours: LFP / ECoG / EEG are categorical slots 1-3 of the reference
# palette (as Figure 2); EEG 16/64/256 a validated one-hue ramp, with
# markers as secondary encoding
C_LFP, C_ECOG = "#257de0", "#f47230"
C_EEG = {"eeg16": "#4fc9ac", "eeg64": "#00957a", "eeg256": "#00594a"}
C_A, C_B = "#ec4647", "#257de0"
SETUPS = [  # key, label, colour, marker
    ("spikes", "Spikes (1000 units)", "k", "*"),
    ("lfp", "LFP (2 Utah)", C_LFP, "o"),
    ("ecog", "ECoG (256)", C_ECOG, "D"),
    ("eeg256", "EEG 256", C_EEG["eeg256"], "o"),
    ("eeg64", "EEG 64", C_EEG["eeg64"], "s"),
    ("eeg16", "EEG 16", C_EEG["eeg16"], "^"),
    ]

t0 = time.time()
p = Params()
p.sim.n_jobs = 8
m = Model(p)
a, g = m.anat, m.grid
ip = m.p.intracranial
taper = m.p.code.taper_mm
print(m.summary())


def cached(name, fn):
    """Section results, pickled in cache/figure3/ (delete to recompute)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    t = time.time()
    out = fn()
    f.write_bytes(pickle.dumps(out))
    print(f"[{name}] computed in {time.time() - t:.0f} s")
    return out


def d2(model, code, arr=None, stage="noise"):
    return float(fisher(model.problem(stage, code, arr))[0, 0])


def make_code(rows, label="", **rate):
    code = Code(np.vstack(rows), "discrete", m.p.code, label=label)
    return code.with_(**rate) if rate else code


def coding(pE, pI=0.0):
    return dict(participating_fraction={"E": pE, "I": pI})


def recordings(utah_centers, grid_center):
    """Utah arrays (one per centre) and an ECoG grid; their models."""
    utah = [ic.utah_array(a, c, ip, name=n)
            for c, n in zip(utah_centers, ("utahA", "utahB"))]
    grid = ic.ecog_grid(a, grid_center, ip, name="hd256")
    return utah, m.intracranial("lfp", utah), m.intracranial("ecog", grid)


def setups(code, utah, m_lfp, m_ecog, wall_sites=None):
    """d'^2 per event of one code for every setup (+ ℑ for reference)."""
    units = spikes.mua_units(m, code, [u.pos for u in utah], N_UNITS,
                             N_MUA, seed=3)
    out = dict(neur=float(fisher(m.problem("neur", code))[0, 0]),
               spikes=spikes.fisher_mua(m, code, units),
               lfp=d2(m_lfp, code, m_lfp.array(list(m_lfp.branch.names))),
               ecog=d2(m_ecog, code))
    out.update({k: d2(m, code, lay) for k, lay in EEG.items()})
    if wall_sites is not None:
        units_w = spikes.mua_units(m, code, wall_sites, N_UNITS, N_MUA,
                                   seed=3)
        out["spikes_walls"] = spikes.fisher_mua(m, code, units_w)
    return out


def alignment(w):
    """|Σ A w n| / Σ A w: 1 for a flat patch, ~0 for cancelling walls."""
    aw = a.area * w
    return float(np.linalg.norm(aw @ a.nn) / aw.sum())


depth = ic.exposure_depth(a)
centers0 = ic.exposed_pairs(a, SEP0, n=1, seed=0)[0]     # Figure 2 pair
code0 = codes.patch_set(a, centers0, RADIUS, params=m.p.code,
                        label="Figure 2 pair")
cmid0 = ic.nearest_exposed(a, a.pos[list(centers0)].mean(0))

# %% [markdown]
# ## (A) Separation sweep
#
# N_PLACE placements per separation, both centres on exposed ROI cortex
# (seed 0: the first placement at 20 mm is Figure 2's). One Utah array at
# each centre, the ECoG grid centred on the exposed vertex nearest the
# midpoint (as Figure 2). Patches with r = 10 mm and the 10 mm taper
# reach 15 mm from their centres: cores overlap below 10 mm, ramps below
# 30 mm (Dice overlap stored per placement).


# %%
def run_A():
    out = {}
    for sep in SEPS:
        rows = []
        for cs in ic.exposed_pairs(a, sep, n=N_PLACE, seed=0):
            code = codes.patch_set(a, cs, RADIUS, params=m.p.code)
            rec = recordings(cs, ic.nearest_exposed(a, a.pos[list(cs)]
                                                    .mean(0)))
            r = setups(code, *rec)
            r.update(centers=cs, overlap=codes.overlap(*code.patterns,
                                                       a.area))
            rows.append(r)
            print(f"  A sep {sep}: {cs} " + ", ".join(
                f"{k} {r[k]:.3g}" for k, *_ in SETUPS) +
                f" ({time.time() - t0:.0f} s)", flush=True)
        out[sep] = rows
    return out


res_A = cached("A_separation", run_A)

# %% [markdown]
# ## (B) Participation: E cells, I cells, both (Figure 2 placement)
#
# Fields are linear in the code and the noise does not depend on it, so the
# field setups scale as p^2; ℑ scales as p (it counts coding neurons);
# MUA in between (5 neurons per unit add coherently). I cells: the kernels'
# inhibitory population (perisomatic synapses, different dipole).


# %%
def run_B():
    rec = recordings(centers0, cmid0)
    out = {}
    for var, f in (("E", lambda q: coding(q, 0.0)),
                   ("I", lambda q: coding(0.0, q)),
                   ("EI", lambda q: coding(q, q))):
        out[var] = {pct: setups(code0.with_(**f(pct / 100)), *rec)
                    for pct in PCT}
        print(f"  B {var} done ({time.time() - t0:.0f} s)", flush=True)
    return out


res_B = cached("B_participation", run_B)

# %% [markdown]
# ## (C) Extent vs intensity: one patch vs rest
#
# Centre: patch A of Figure 2 (exposed). The Utah array and the ECoG grid
# are centred there. Fixed count: p_E(r) = 10 % x (Σ A w at r = 10 mm) /
# (Σ A w at r), skipped where it would exceed 100 %. Fixed fraction: 10 %.


# %%
def run_C():
    cA = centers0[0]
    rec = recordings([cA], cA)
    w10 = codes.patch(a, cA, RADIUS, taper)
    n_ref = 0.1 * (a.area * w10).sum()                  # mm^2 x fraction
    out = dict(count={}, fraction={}, area={}, pE={})
    for r in EXTENT_R:
        w = codes.patch(a, cA, r, taper)
        area_w = float((a.area * w).sum())
        pE = n_ref / area_w
        out["area"][r], out["pE"][r] = area_w, pE
        out["fraction"][r] = setups(make_code([np.zeros_like(w), w],
                                              **coding(0.1)), *rec)
        if pE <= 1:
            out["count"][r] = setups(make_code([np.zeros_like(w), w],
                                               **coding(pE)), *rec)
        print(f"  C r {r}: p_E {pE:.3g} ({time.time() - t0:.0f} s)",
              flush=True)
    dens_E = m.kernels.density["E"]
    out["n_coding_fixed"] = float(n_ref * dens_E)
    return out


res_C = cached("C_extent", run_C)

# %% [markdown]
# ## (D, E) Opposite walls of the central sulcus
#
# Pairs (u, v): u on the precentral, v on the postcentral wall, both > 8 mm
# below the envelope, 4-10 mm apart (Euclidean), normals anti-parallel and
# facing each other (each points towards the other wall: the interior of
# a sulcus, not the two sides of a gyrus), > 20 mm apart along the cortex
# (patches of r = 5 mm reach 10 mm, so they do not overlap). N_SULC pairs
# spread along the sulcus. Utah arrays on the gyral crowns nearest to each
# wall centre (same gyrus; ic.nearest_crown); the ECoG grid on the
# exposed vertex nearest the midpoint. Codes: wall A vs wall B; both walls vs rest; each wall vs
# rest. Cancellation index = d'^2(both) / (sqrt d'^2(A) + sqrt d'^2(B))^2:
# 1 if the two fields add, 0 if they cancel.


# %%
def sulcal_pairs():
    roi, lab = a.roi_idx, a.labels
    pre = a.label_names.index("precentral-lh")
    post = a.label_names.index("postcentral-lh")
    U = roi[(lab[roi] == pre) & (depth[roi] > 8)]
    V = roi[(lab[roi] == post) & (depth[roi] > 8)]
    cand = []
    for u in U:
        dv = a.pos[V] - a.pos[u]
        e = np.linalg.norm(dv, axis=1)
        ok = ((e > 4) & (e < 10) & (a.nn[V] @ a.nn[u] < -0.8)
              & (dv @ a.nn[u] > 0) & ((-dv * a.nn[V]).sum(1) > 0))
        if ok.any():
            geo = a.geodesic_from(u, limit=60)
            cand += [(int(u), int(v)) for v in V[ok] if geo[v] > 20]
    mids = np.array([a.pos[[u, v]].mean(0) for u, v in cand])
    sel = [int(np.argmin(mids[:, 2]))]                  # deepest first
    dmin = np.linalg.norm(mids - mids[sel[0]], axis=1)
    while len(sel) < min(N_SULC, len(cand)):
        j = int(np.argmax(dmin))
        sel.append(j)
        dmin = np.minimum(dmin, np.linalg.norm(mids - mids[j], axis=1))
    print(f"  sulcal candidates: {len(cand)}; chose {len(sel)}")
    return [cand[i] for i in sel]


def run_E():
    out = []
    for u, v in sulcal_pairs():
        wu = codes.patch(a, u, R_SULC, taper)
        wv = codes.patch(a, v, R_SULC, taper)
        z = np.zeros_like(wu)
        utah_c = [ic.nearest_crown(a, a.pos[u], label=a.labels[u]),
                  ic.nearest_crown(a, a.pos[v], label=a.labels[v])]
        rec = recordings(utah_c, ic.nearest_exposed(
            a, a.pos[[u, v]].mean(0), roi=False))
        walls = [a.pos[[u]], a.pos[[v]]]
        r = dict(pair=(u, v), utah=utah_c,
                 depth=(float(depth[u]), float(depth[v])),
                 euclid=float(np.linalg.norm(a.pos[u] - a.pos[v])),
                 align=(alignment(wu), alignment(wv)),
                 normal_dot=float(((a.area * wu) @ a.nn) @ ((a.area * wv)
                                                           @ a.nn)
                                  / np.linalg.norm((a.area * wu) @ a.nn)
                                  / np.linalg.norm((a.area * wv) @ a.nn)))
        for name, rows in (("wall_vs_wall", [wu, wv]),
                           ("both_vs_rest", [z, np.maximum(wu, wv)]),
                           ("A_vs_rest", [z, wu]), ("B_vs_rest", [z, wv])):
            r[name] = setups(make_code(rows), *rec, wall_sites=walls)
        out.append(r)
        print(f"  E pair {u, v}: EEG256 both {r['both_vs_rest']['eeg256']:.3g}"
              f" A {r['A_vs_rest']['eeg256']:.3g} B "
              f"{r['B_vs_rest']['eeg256']:.3g} ({time.time() - t0:.0f} s)",
              flush=True)
    return out


res_E = cached("E_sulcus", run_E)

# %% [markdown]
# ## (F) Depth and alignment (EEG only)
#
# One patch (r = R_DEPTH) vs rest centred at every ROI vertex. All codes
# share one spectrum, so per array d'^2 = G^T F G with G = L (w * area)
# (as Figure 2f, g).


# %%
def info_matrix(arr):
    prob = m.problem("noise", code0, arr)
    (G0, S), = prob.terms
    eye = SensorProblem([(np.eye(prob.d), S)], prob.noise, prob.weights,
                        prob.array)
    L = m.eeg.lead(prob.array)
    contrast = code0.patterns[1] - code0.patterns[0]
    assert np.allclose(L @ (contrast * a.area), G0[:, 0])
    return fisher(eye), L


def run_F():
    out = dict(center=[], depth_w=[], align=[], area=[])
    mats = {k: info_matrix(lay) for k, lay in EEG.items()}
    for k in EEG:
        out[k] = []
    for c in a.roi_idx:
        w = codes.patch(a, c, R_DEPTH, taper)
        aw = a.area * w
        out["center"].append(int(c))
        out["depth_w"].append(float(aw @ depth / aw.sum()))
        out["align"].append(alignment(w))
        out["area"].append(float(aw.sum()))
        for k, (F, L) in mats.items():
            G = L @ aw
            out[k].append(float(G @ F @ G))
    return {k: np.array(v) for k, v in out.items()}


res_F = cached("F_depth", run_F)

# %% [markdown]
# ## (G-I) Where the electrodes go (Figure 2 code)
#
# Any subset S of GSN-256: transform the 256-channel problem to S's
# reference-free coordinates (exact: checked against m.problem for the
# standard layouts). Greedy: best pair, then add the electrode that most
# increases d'^2, up to K_MAX. Lines: GSN electrodes within 12 mm of the
# plane through the electrode (AFz or Pz, from standard_1005) and both
# preauricular points, 16 spread evenly from left to right.


# %%
arr256 = m.array("gsn256")
P256 = m.problem("noise", code0, arr256)
Q = arr256.basis                                       # (256, 255)
gsn_pos = m.eeg.master.pos[arr256.idx]


def subset_problem(S, prob=P256, T_extra=None):
    """Problem seen by GSN subset S (or by T_extra @ y, y the 256-channel
    working coordinates)."""
    T = T_extra if T_extra is not None else \
        ref_free_basis(len(S)).T @ Q[np.asarray(S)]
    return SensorProblem([(T @ G, s) for G, s in prob.terms],
                         prob.noise.transform(T.T), prob.weights,
                         prob.array)


def d2_subset(S, prob=P256):
    return float(fisher(subset_problem(S, prob))[0, 0])


def line_through(name, n=16, width_mm=12.0):
    names, pos = _standard_positions("standard_1005")
    e = _directions(pos)[names.index(name)]
    j = int(np.argmax(_directions(gsn_pos) @ e))      # nearest GSN by angle
    fid = m.eeg.master.fiducials
    lpa, rpa = fid["lpa"], fid["rpa"]
    nrm = np.cross(rpa - lpa, gsn_pos[j] - lpa)
    nrm /= np.linalg.norm(nrm)
    near = np.flatnonzero(np.abs((gsn_pos - lpa) @ nrm) < width_mm)
    order = near[np.argsort((gsn_pos[near] - lpa) @ (rpa - lpa))]
    pick = np.unique(np.round(np.linspace(0, len(order) - 1, n)).astype(int))
    return [int(i) for i in order[pick]], int(j)


def run_GHI():
    t = time.time()
    n = len(arr256.idx)
    best, pair = -1, None
    for i in range(n):                      # best pair
        for j in range(i + 1, n):
            v = d2_subset([i, j])
            if v > best:
                best, pair = v, [i, j]
    greedy, curve = list(pair), [best]
    while len(greedy) < K_MAX:
        rest = [i for i in range(n) if i not in greedy]
        vals = [d2_subset(greedy + [i]) for i in rest]
        k = int(np.argmax(vals))
        greedy.append(rest[k])
        curve.append(vals[k])
    print(f"  greedy to {K_MAX}: {time.time() - t:.0f} s", flush=True)
    ch = -Q @ P256.terms[0][0][:, 0]       # noise-free A - B (contrast B - A)
    peak = int(np.argmax(np.abs(ch)))
    by_dist = list(np.argsort(np.linalg.norm(gsn_pos - gsn_pos[peak],
                                             axis=1)))
    std16 = [list(arr256.idx).index(i) for i in m.array("openbci16").idx]
    ant, ant_c = line_through("AFz")
    post, post_c = line_through("Pz")
    sets = dict(optimal=greedy[:16], near=by_dist[:16], standard=std16,
                anterior=ant, posterior=post)
    d2_sets = {k: d2_subset(S) for k, S in sets.items()}
    rng = np.random.default_rng(0)
    rand16 = np.array([d2_subset(rng.choice(n, 16, replace=False))
                       for _ in range(N_RANDOM)])
    ks = np.arange(2, K_MAX + 1)
    near_curve = np.array([d2_subset(by_dist[:k]) for k in ks])
    uniform = {k: d2(m, code0, f"n{k}") for k in (4, 8, 16, 32, 64, 128,
                                                  256)}
    montages = {lay: d2(m, code0, lay) for lay in
                ("muse", "openbci8", "openbci16", "emotiv14", "10-20",
                 "biosemi32", "10-10", "biosemi128", "gsn256")}
    n_mont = {lay: m.array(lay).n_electrodes for lay in montages}
    return dict(sets=sets, d2_sets=d2_sets, rand16=rand16, greedy=greedy,
                greedy_curve=np.array(curve), ks=ks, near_curve=near_curve,
                uniform=uniform, montages=montages, n_montage=n_mont,
                peak=peak, line_centres=dict(AFz=ant_c, Pz=post_c),
                topo=ch)


res_GHI = cached("GHI_electrodes", run_GHI)

# %% [markdown]
# ## (J, K) "Super-resolution": inferring 256 channels from 16 or 64
#
# ZUNA1.1 (Zyphra; 380M-parameter diffusion autoencoder trained on ~3.5 M
# channel-hours of EEG) infers EEG at unrecorded scalp positions. It is given
# continuous simulated recordings of the 16 (OpenBCI layout) or 64 (10-10)
# measured channels and infers the other GSN-256 channels; it never sees
# their data (superres.zuna_upsample). By the data-processing inequality the
# inferred 256 channels cannot carry more information than the measured ones.
#   ideal observer: measured 16 / 64 vs real 256 (exact).
#   decoder: shrinkage LDA on window means (SR_WIN) of the measured channels,
#     the ZUNA 256 (measured + inferred), and the real 256, same events, half
#     for training; d'^2 = 2 Phi^-1(AUC)^2.
# Recordings: SR_FILE_EVENTS events (one per second, balanced random order)
# per file, Gaussian noise generated over the whole file (no seams). ZUNA
# runs on CPU in 1 s segments (= one event) with SR_STEPS diffusion steps;
# results are cached per batch of files (JK_zuna_<montage>_<batch>.pkl).
# Code: Figure 2 pair with 30 % of E cells (d'^2 9x Figure 2's).


# %%
SR_IN = {"eeg16": "openbci16", "eeg64": "10-10"}


def sr_setup():
    code_sr = code0.with_(**coding(SR_PE))
    names = [m.eeg.master.names[i] for i in arr256.idx]
    sub = {k: [list(arr256.idx).index(i) for i in m.array(lay).idx]
           for k, lay in SR_IN.items()}
    return code_sr, names, sub


def sr_files():
    """(labels, seed) per file; balanced classes within each file."""
    n_files = 2 * SR_EVENTS_PER_CLASS // SR_FILE_EVENTS
    rng = np.random.default_rng(7)
    return [(rng.permutation(np.repeat([0, 1], SR_FILE_EVENTS // 2)),
             3000 + i) for i in range(n_files)]


def window_means(V):
    """(n_ch, n_events * fs) -> (n_events, n_ch) means over SR_WIN."""
    n = int(superres.ZUNA_FS)
    t = np.arange(n) / superres.ZUNA_FS
    w = (t >= SR_WIN[0]) & (t < SR_WIN[1])
    return V.reshape(V.shape[0], -1, n)[:, :, w].mean(-1).T


def run_JK_sim():
    """Measured and real-256 features of all events (cheap)."""
    code_sr, names, sub = sr_setup()
    P_sr = m.problem("noise", code_sr, arr256)
    ideal = {k: d2_subset(S, P_sr) for k, S in sub.items()}
    ideal["real256"] = d2(m, code_sr, arr256)
    feats, labels = [], []
    for lab, seed in sr_files():
        V = superres.continuous_recording(m, code_sr, arr256, lab, seed=seed)
        feats.append(window_means(V))
        labels.append(lab)
    print(f"  J/K ideal: {ideal}", flush=True)
    return dict(ideal=ideal, real256=np.concatenate(feats).astype(np.float32),
                y=np.concatenate(labels))


def run_JK_zuna(key, batch):
    """ZUNA 256 features (and fit to the true channels) for one batch of
    files, inferring from the SR_IN[key] channels."""
    import shutil
    code_sr, names, sub = sr_setup()
    files = sr_files()[batch * SR_BATCH:(batch + 1) * SR_BATCH]
    recs = [superres.continuous_recording(m, code_sr, arr256, lab, seed=sd)
            .astype(np.float32) for lab, sd in files]
    work = CACHE / f"zuna_{key}_{batch}"
    t = time.time()
    out = superres.zuna_upsample(recs, names, [names[i] for i in sub[key]],
                                 work, sample_steps=SR_STEPS, threads=12)
    add = np.setdiff1d(np.arange(256), sub[key])
    r = [np.median([np.corrcoef(Y[i], V[i])[0, 1] for i in add])
         for Y, V in zip(out, recs)]
    sd = [np.median(Y[add].std(1) / V[add].std(1)) for Y, V in zip(out, recs)]
    shutil.rmtree(work)
    print(f"  J/K ZUNA {key} batch {batch}: {time.time() - t:.0f} s, "
          f"r {np.median(r):.3f}, sd ratio {np.median(sd):.2f}", flush=True)
    return dict(feats=np.concatenate([window_means(Y) for Y in out])
                .astype(np.float32), r=r, sd_ratio=sd)


def run_JK():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import roc_auc_score
    sim = cached("JK_sim", run_JK_sim)
    code_sr, names, sub = sr_setup()
    n_batch = -(-len(sr_files()) // SR_BATCH)
    feats = {"real256": sim["real256"]}
    fit = {}
    for key in SR_IN:
        feats[f"m{key[3:]}"] = sim["real256"][:, sub[key]]
        zs = [cached(f"JK_zuna_{key}_{b}", lambda: run_JK_zuna(key, b))
              for b in range(n_batch)]
        feats[f"z{key[3:]}"] = np.concatenate([z["feats"] for z in zs])
        fit[key] = dict(r=float(np.median(sum([z["r"] for z in zs], []))),
                        sd_ratio=float(np.median(
                            sum([z["sd_ratio"] for z in zs], []))))
    y = sim["y"]
    perm = np.random.default_rng(0).permutation(len(y))
    tr, te = perm[:len(y) // 2], perm[len(y) // 2:]
    lda, topo = {}, {}
    for k, F_ in feats.items():
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        clf.fit(F_[tr], y[tr])
        auc = roc_auc_score(y[te], clf.decision_function(F_[te]))
        lda[k] = float(2 * norm.ppf(max(auc, 0.5)) ** 2)
        topo[k] = F_[y == 0].mean(0) - F_[y == 1].mean(0)
    print(f"  J/K LDA d'^2: {lda}; ZUNA fit: {fit}", flush=True)
    return dict(ideal=sim["ideal"], lda=lda, topo=topo, fit=fit, sub=sub,
                n_events=int(len(y)), steps=SR_STEPS)


res_JK = run_JK()

# %% [markdown]
# ## (L) The budget for practical setups (Figure 2 code)
#
# ℑ -> dip -> bg -> proj -> chan -> noise for LFP, ECoG and EEG from a
# 4-channel dry headband to a 256-channel wet net. The trunk (ℑ, dip, bg)
# is shared; proj is per modality; chan per montage; noise per electrode
# type. The intracranial dense fields are skipped (STAGES_IC): the LFP
# lattice has ~12,000 points and its near-field shot noise needs tens of
# GB; their lines join bg directly to chan.

# %%
SETUPS_L = [  # key, label, colour, line style, model kind, layout
    ("lfp", "LFP: 2 Utah", C_LFP, "-", "lfp", None),
    ("ecog", "ECoG: 256", C_ECOG, "-", "ecog", None),
    ("w256", "EEG 256 wet", C_EEG["eeg256"], "-", "wet", "gsn256"),
    ("w64", "EEG 64 wet", C_EEG["eeg64"], "-", "wet", "10-10"),
    ("w32", "EEG 32 wet", C_EEG["eeg64"], ":", "wet", "biosemi32"),
    ("w16", "EEG 16 wet", C_EEG["eeg16"], "-", "wet", "openbci16"),
    ("d16", "EEG 16 dry", C_EEG["eeg16"], "--", "dry", "openbci16"),
    ("d8", "EEG 8 dry", "0.45", "--", "dry", "openbci8"),
    ("d4", "EEG 4 dry (headband)", "0.7", "--", "dry", "muse")]


STAGES_IC = tuple(s for s in STAGES if s != "proj")


def run_L():
    m_dry = m.with_(instrument=dict(electrode="dry"))
    utah, m_lfp, m_ecog = recordings(centers0, cmid0)
    out = {}
    for key, _, _, _, kind, lay in SETUPS_L:
        if kind == "lfp":
            b = budget(m_lfp, code0, m_lfp.array(["utahA", "utahB"]),
                       stages=STAGES_IC)
        elif kind == "ecog":
            b = budget(m_ecog, code0, None, stages=STAGES_IC)
        else:
            b = budget(m if kind == "wet" else m_dry, code0, lay,
                       stages=STAGES)
        out[key] = {s: float(b.F[s][0, 0]) if s in b.F else float("nan")
                    for s in STAGES}
        print(f"  L {key}: " + ", ".join(f"{s} {v:.3g}" for s, v in
                                        out[key].items()), flush=True)
    return out


res_L = cached("L_budgets", run_L)
print(f"all sections done ({time.time() - t0:.0f} s)")

# %% [markdown]
# ## Figure

# %%
plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 7,
                     "axes.labelsize": 6.5, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.fontsize": 5.5})
fig = plt.figure(figsize=(7.2, 10.6))
gs = fig.add_gridspec(4, 3, hspace=0.62, wspace=0.42,
                      left=0.08, right=0.98, top=0.945, bottom=0.04)
ax = {}
for i, row in enumerate(["ABC", "DEF", "GHI", "JKL"]):
    for j, k in enumerate(row):
        if k not in "GJ":
            ax[k] = fig.add_subplot(gs[i, j])
gsG = gs[2, 0].subgridspec(2, 3, wspace=0.05, hspace=0.25)
axG = [fig.add_subplot(gsG[i // 3, i % 3]) for i in range(5)]
gsJ = gs[3, 0].subgridspec(2, 3, wspace=0.05, hspace=0.3)
axJ = [fig.add_subplot(gsJ[i // 3, i % 3]) for i in range(6)]


def d2_line(axx, label=True):
    axx.axhline(4, c="0.6", lw=0.6, ls="--", zorder=0)
    if label:
        axx.text(1.0, 4, "d′ = 2 in one event ", transform=axx.get_yaxis_transform(),
                 ha="right", va="bottom", fontsize=5, color="0.45")


# (A) separation
axx = ax["A"]
for key, lab, col, mk in SETUPS:
    med = [np.median([r[key] for r in res_A[s]]) for s in SEPS]
    for s in SEPS:
        axx.scatter([s] * len(res_A[s]), [r[key] for r in res_A[s]], s=3,
                    color=col, alpha=0.25, lw=0)
    axx.plot(SEPS, med, "-", marker=mk, ms=3 if mk != "*" else 5, c=col,
             lw=1.0, label=lab)
axx.axvspan(0, 10, color="0.93", lw=0, zorder=0)
axx.text(5, 0.01, "cores\noverlap", transform=axx.get_xaxis_transform(),
         ha="center", va="bottom", fontsize=5, color="0.4")
d2_line(axx)
neur_A = np.median([r["neur"] for r in res_A[20]])
axx.set(yscale="log", xlim=(0, 52), xlabel="patch separation (mm)",
        ylabel="d′² per event")
axx.set_title(f"Separation ($\\mathcal{{I}}$ ≈ {neur_A:.1e})")
handles, labels_ = axx.get_legend_handles_labels()
fig.legend(handles, labels_, loc="upper center", ncol=6, frameon=False,
           bbox_to_anchor=(0.5, 0.995), fontsize=7, handlelength=2.0)

# (B) participation
axx = ax["B"]
for var, ls in (("E", "-"), ("I", "--"), ("EI", ":")):
    for key, lab, col, mk in SETUPS:
        axx.plot(PCT, [res_B[var][q][key] for q in PCT], ls=ls, c=col,
                 lw=0.9, marker=mk if var == "E" else None, ms=2.5)
d2_line(axx, label=False)
axx.plot([], [], "k-", lw=0.9, label="E cells")
axx.plot([], [], "k--", lw=0.9, label="I cells")
axx.plot([], [], "k:", lw=0.9, label="E and I")
axx.set(xscale="log", yscale="log", xlabel="% of cells coding",
        ylabel="d′² per event", title="Participation (20 mm pair)")
axx.legend(frameon=False, loc="upper left")

# (C) extent vs intensity
axx = ax["C"]
for key, lab, col, mk in SETUPS:
    rs = sorted(res_C["count"])
    axx.plot(rs, [res_C["count"][r][key] for r in rs], "-", marker=mk,
             ms=2.5, c=col, lw=0.9)
    axx.plot(EXTENT_R, [res_C["fraction"][r][key] for r in EXTENT_R], "--",
             c=col, lw=0.7)
d2_line(axx, label=False)
axx.plot([], [], "k-", lw=0.9,
         label=f"{res_C['n_coding_fixed'] / 1e6:.1f} M coding cells")
axx.plot([], [], "k--", lw=0.7, label="10 % of E cells")
axx.set(yscale="log", xlabel="patch radius (mm)", ylabel="d′² per event",
        title="Extent vs intensity (one patch)")
axx.legend(frameon=False, loc="lower right")


# (D) sulcus cross-section
def slice_surface(rr, tris, origin, e1, e2, nrm):
    dist = (rr - origin) @ nrm
    s = np.sign(dist)[tris]
    hit = tris[(s.min(1) < 0) & (s.max(1) > 0)]
    segs = []
    for t in hit:
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            di, dj = dist[t[i]], dist[t[j]]
            if di * dj < 0:
                x = rr[t[i]] + di / (di - dj) * (rr[t[j]] - rr[t[i]])
                pts.append([(x - origin) @ e1, (x - origin) @ e2])
        if len(pts) == 2:
            segs.append(pts)
    return segs


axx = ax["D"]
import mne                                            # noqa: E402
fs = ROOT / "cache" / "mne_data" / "fsaverage"
r0 = res_E[0]
u, v = r0["pair"]
mid = a.pos[[u, v]].mean(0)
# axial section through the pair's midpoint: on the lateral convexity it cuts
# the central sulcus across (an oblique plane cuts the gyri at a slant and
# makes the sulci look far too wide). Horizontal: anterior; vertical:
# lateral (outward for the left hemisphere).
e1 = np.array([0.0, 1.0, 0.0])
n_env = np.array([-1.0, 0.0, 0.0])
nrm = np.cross(e1, n_env)
for surf, col, lw in (("surf/lh.pial", "0.35", 0.6),
                      ("surf/lh.white", "0.7", 0.5),
                      ("bem/inner_skull.surf", "0.55", 0.5),
                      ("bem/outer_skull.surf", "0.55", 0.5),
                      ("bem/outer_skin.surf", "0.3", 0.6)):
    rr, tris = mne.read_surface(fs / surf, verbose=False)
    axx.add_collection(LineCollection(slice_surface(rr, tris, mid, e1, n_env,
                                                    nrm), colors=col, lw=lw))
near_plane = np.abs((a.pos - mid) @ nrm) < 3.0
for c, col in ((u, C_A), (v, C_B)):
    w = codes.patch(a, c, R_SULC, taper)
    sel = near_plane & (w > 0.05)
    xy = np.c_[(a.pos[sel] - mid) @ e1, (a.pos[sel] - mid) @ n_env]
    axx.scatter(*xy.T, s=6, color=col, alpha=0.3 + 0.7 * w[sel], lw=0)
    dvec = (a.area * w) @ a.nn
    dvec /= np.linalg.norm(dvec)
    p0 = np.array([(a.pos[c] - mid) @ e1, (a.pos[c] - mid) @ n_env])
    axx.annotate("", p0 + 8 * np.array([dvec @ e1, dvec @ n_env]), p0,
                 arrowprops=dict(arrowstyle="-|>,head_width=0.25", color="k",
                                 lw=1.2, shrinkA=0, shrinkB=0), zorder=5)
for uc in r0["utah"]:
    U_ = ic.utah_array(a, uc, ip)
    U_pos = U_.pos[np.abs((U_.pos - mid) @ nrm) < 3.0]   # in the section
    xy = np.c_[(U_pos - mid) @ e1, (U_pos - mid) @ n_env]
    axx.scatter(*xy.T, s=1, c="k", lw=0)
grid_D = ic.ecog_grid(a, ic.nearest_exposed(a, mid, roi=False), ip)
gsel = np.abs((grid_D.pos - mid) @ nrm) < 2.0
axx.scatter((grid_D.pos[gsel] - mid) @ e1, (grid_D.pos[gsel] - mid) @ n_env,
            s=4, marker="s", c=C_ECOG, lw=0)
for c, lab, col in ((u, "A", C_A), (v, "B", C_B)):
    axx.text((a.pos[c] - mid) @ e1, (a.pos[c] - mid) @ n_env - 3, lab,
             color=col, fontsize=7, weight="bold", ha="center", va="top")
axx.set(xlim=(-25, 25), ylim=(-25, 42), aspect="equal",
        title="Central sulcus (axial section)")
axx.set_xlabel("anterior (mm)  (arrows: mean dipole; black: Utah, "
               "orange: ECoG; near the section)", labelpad=1, fontsize=5)
axx.set_ylabel("lateral (mm)", labelpad=1, fontsize=5)

# (E) sulcus per setup
axx = ax["E"]
keys_E = [("spikes", "spikes\ncrowns"), ("spikes_walls", "spikes\nwalls"),
          ("lfp", "LFP"), ("ecog", "ECoG"), ("eeg16", "EEG\n16"),
          ("eeg64", "EEG\n64"), ("eeg256", "EEG\n256")]
conds = [("wall_vs_wall", "A vs B", "k", "o"),
         ("both_vs_rest", "A+B vs rest", "#8c4fc4", "s"),
         ("one", "one wall vs rest", "0.55", "^")]
for ci, (cn, lab, col, mk) in enumerate(conds):
    for xi, (k, _) in enumerate(keys_E):
        if cn == "one":
            vals = [0.5 * (r["A_vs_rest"][k] + r["B_vs_rest"][k])
                    for r in res_E]
        else:
            vals = [r[cn][k] for r in res_E]
        x = xi + (ci - 1) * 0.22
        axx.scatter([x] * len(vals), vals, s=4, color=col, alpha=0.3, lw=0)
        axx.scatter(x, np.median(vals), s=14, color=col, marker=mk, lw=0,
                    label=lab if xi == 0 else None)
d2_line(axx, label=False)
with np.errstate(invalid="ignore", divide="ignore"):
    # nan where neither wall alone is recorded (spikes at the crowns)
    canc = {k: np.median([r["both_vs_rest"][k]
                          / (np.sqrt(r["A_vs_rest"][k])
                             + np.sqrt(r["B_vs_rest"][k])) ** 2
                          for r in res_E]) for k, _ in keys_E}
for xi, (k, _) in enumerate(keys_E):
    axx.text(xi, 1.0, f"{canc[k]:.2f}" if np.isfinite(canc[k]) else "–", transform=axx.get_xaxis_transform(),
             ha="center", va="bottom", fontsize=4.5, color="#8c4fc4")
axx.text(-0.02, 1.0, "cancel.", transform=axx.transAxes, ha="right",
         va="bottom", fontsize=4.5, color="#8c4fc4")
axx.set_xticks(range(len(keys_E)), [l for _, l in keys_E], fontsize=4.5)
axx.set(yscale="log", ylabel="d′² per event")
axx.set_title("Sulcus: discriminate vs detect", pad=9)
axx.legend(frameon=False, loc="lower left", fontsize=5)

# (F) depth and alignment
axx = ax["F"]
sc = axx.scatter(res_F["depth_w"], res_F["eeg256"], c=res_F["align"],
                 cmap="Blues", vmin=0, vmax=1, s=3, lw=0)
axx.set(yscale="log", xlabel="patch depth below the envelope (mm)",
        ylabel="d′² per event (EEG 256)",
        title=f"Depth and alignment (r = {R_DEPTH:g} mm vs rest)")
cb = fig.colorbar(sc, ax=axx, fraction=0.05, pad=0.02)
cb.set_label("alignment of normals", fontsize=5.5)
cb.ax.tick_params(labelsize=5)

# (G) 16-electrode sets on the topography
names_G = [("optimal", "optimal"), ("near", "near the code"),
           ("standard", "standard 16"), ("anterior", "AFz line"),
           ("posterior", "Pz line")]
for axg, (k, lab) in zip(axG, names_G):
    mask = np.zeros(256, bool)
    mask[res_GHI["sets"][k]] = True
    viz.plot_topo(m, arr256, res_GHI["topo"], ax=axg, cmap="RdBu_r",
                  contours=0, sensors=False, mask=mask,
                  mask_params=dict(marker="o", markerfacecolor="k",
                                   markeredgecolor="k", markersize=1.6))
    axg.set_title(f"{lab}\n{res_GHI['d2_sets'][k]:.3g}", fontsize=5,
                  pad=1)
axG[0].text(-0.15, 1.35, "16 electrodes (d′² per event)",
            transform=axG[0].transAxes, fontsize=6.5)

# (H) d'^2 of the 16-electrode sets
axx = ax["H"]
xs = np.arange(len(names_G) + 1)
axx.scatter(np.full(N_RANDOM, xs[-1]) + np.random.default_rng(1).uniform(
    -0.2, 0.2, N_RANDOM), res_GHI["rand16"], s=2, c="0.6", lw=0)
axx.scatter(xs[:-1], [res_GHI["d2_sets"][k] for k, _ in names_G], s=16,
            c=C_EEG["eeg16"], marker="^", zorder=3)
for k, ls in (("10-10", "--"), ("gsn256", ":")):
    axx.axhline(res_GHI["montages"][k], c=C_EEG["eeg64" if k == "10-10"
                                               else "eeg256"],
                ls=ls, lw=0.8)
    axx.text(xs[-1] + 0.4, res_GHI["montages"][k],
             "EEG 64" if k == "10-10" else "EEG 256", fontsize=5,
             va="bottom", ha="right", color="0.3")
axx.set_xticks(xs, [l.replace(" line", "") for _, l in names_G]
               + ["random"], rotation=35, ha="right", fontsize=5)
axx.set(yscale="log", ylabel="d′² per event", title="Where 16 electrodes go")

# (I) number of electrodes
axx = ax["I"]
ks = res_GHI["ks"]
axx.plot(ks, res_GHI["greedy_curve"], c=C_EEG["eeg256"], lw=1.0,
         label="optimal for this code")
axx.plot(ks, res_GHI["near_curve"], c=C_EEG["eeg16"], lw=1.0,
         label="nearest to the code")
uk = sorted(res_GHI["uniform"])
axx.plot(uk, [res_GHI["uniform"][k] for k in uk], "o--", ms=2.5, c="0.5",
         lw=0.8, label="evenly spread")
axx.scatter([res_GHI["n_montage"][l] for l in res_GHI["montages"]],
            list(res_GHI["montages"].values()), s=10, marker="s",
            c=C_EEG["eeg64"], zorder=3, label="standard montages")
axx.set(xscale="log", yscale="log", xlabel="EEG electrodes",
        ylabel="d′² per event", title="How many vs where")
axx.legend(frameon=False, loc="lower right")

# (J) super-resolution topographies
names_J = [("real256", "real 256", None), ("m64", "measured 64", "10-10"),
           ("z64", "ZUNA: 64 → 256", None), (None, None, None),
           ("m16", "measured 16", "openbci16"), ("z16", "ZUNA: 16 → 256", None)]
vlim = max(np.abs(res_JK["topo"][k]).max() for k, _, _ in names_J if k)
# one head for all maps: sphere fitted to the 256 electrodes (MNE would fit
# each subset separately and draw heads of different sizes)
_P = gsn_pos * 1e-3
_A = np.c_[2 * _P, np.ones(len(_P))]
_c = np.linalg.lstsq(_A, (_P ** 2).sum(1), rcond=None)[0]
sphere_J = (*_c[:3], float(np.sqrt(_c[3] + (_c[:3] ** 2).sum())))
for axj, (k, lab, lay) in zip(axJ, names_J):
    if k is None:
        axj.axis("off")
        continue
    viz.plot_topo(m, m.array(lay) if lay else arr256, res_JK["topo"][k],
                  ax=axj, cmap="RdBu_r", contours=0, sensors=False,
                  vlim=(-vlim, vlim), sphere=sphere_J, extrapolate="head")
    axj.set(xlim=axJ[0].get_xlim(), ylim=axJ[0].get_ylim())
    axj.set_title(lab, fontsize=5, pad=1)
axJ[0].text(-0.15, 1.3, "A − B, window mean (30 % coding)",
            transform=axJ[0].transAxes, fontsize=6.5)

# (K) super-resolution information
axx = ax["K"]
cats = [("m16", "measured\n16", "eeg16"), ("z16", "ZUNA\n16→256", "eeg16"),
        ("m64", "measured\n64", "eeg64"), ("z64", "ZUNA\n64→256", "eeg64"),
        ("real256", "real\n256", "eeg256")]
xk = np.array([0, 1.15, 2.6, 3.75, 5.1])
ideal = res_JK["ideal"]
axx.scatter(xk[[0, 2, 4]], [ideal["eeg16"], ideal["eeg64"], ideal["real256"]],
            s=18, marker="o", facecolor="white", edgecolor="k",
            label="ideal observer (all data)", zorder=3)
axx.scatter(xk, [res_JK["lda"][k] for k, _, _ in cats], s=14, marker="s",
            c=[C_EEG[c] for _, _, c in cats], label="LDA, window means",
            zorder=3)
for x, key in ((xk[1], "eeg16"), (xk[3], "eeg64")):
    axx.plot([x - 1.4, x + 0.3], [ideal[key]] * 2, ls=":", c="0.5", lw=0.7)
axx.text(xk[3] + 0.3, ideal["eeg64"], " ≤ measured", ha="left",
         va="center", fontsize=4.5, color="0.35")
axx.set_xticks(xk, [l for _, l, _ in cats], fontsize=5)
axx.set(ylabel="d′² per event", ylim=(0, None), xlim=(-0.6, 5.6),
        title="“Super-resolution” adds no information")
axx.legend(frameon=False, loc="upper left")

# (L) practical budgets. Shared stages are drawn once (gray trunk): all
# setups share ℑ to + backgr., all EEG share the dense field, and EEG 16 wet
# and dry share the electrodes; each setup is drawn from where it departs.
# Markers: intracranial ^, wet o, dry s.
axx = ax["L"]
xs = np.arange(len(STAGES))
MK_L = {"lfp": "^", "ecog": "^", "wet": "o", "dry": "s"}
START_L = {"lfp": 2, "ecog": 2, "d16": 4}           # default: 3 (EEG)
v0 = np.array([res_L["w64"][s] for s in STAGES])
axx.plot(xs[:4], v0[:4], c="0.55", lw=0.9, marker="o", ms=1.8, mfc="0.55",
         zorder=3, label="shared stages")
for key, lab, col, ls, kind, lay in SETUPS_L:
    vals = np.array([res_L[key][s] for s in STAGES])
    ok = np.isfinite(vals) & (xs >= START_L.get(key, 3))
    axx.plot(xs[ok], vals[ok], ls=ls, c=col, lw=0.9, marker=MK_L[kind],
             ms=2.4, markevery=list(range(1, ok.sum())), zorder=2,
             label=f"{lab} ({vals[-1]:.2g})")
d2_line(axx, label=False)
axx.set_xticks(xs, [r"$\mathcal{I}$", "currents", "+ backgr.", "dense field",
                    "electrodes", "+ instr."], rotation=35, ha="right",
               fontsize=5)
axx.set(yscale="log", ylabel="d′² per event",
        title="From neurons to electrodes")
axx.text(0.98, 0.98, "LFP, ECoG: dense field\nnot computed", fontsize=4.5,
         color="0.4", ha="right", va="top", transform=axx.transAxes)
axx.legend(frameon=False, loc="lower left", fontsize=4.5, handlelength=1.8)

for k in "ABCDEFHIKL":
    bb = ax[k].get_position()
    fig.text(bb.x0 - 0.055, bb.y1 + 0.012, f"({k})", fontsize=8,
             weight="bold", va="bottom")
for k, axs in (("G", axG), ("J", axJ)):
    bb = axs[0].get_position()
    fig.text(bb.x0 - 0.04, bb.y1 + 0.03, f"({k})", fontsize=8,
             weight="bold", va="bottom")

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


numbers = dict(A_separation=res_A, B_participation=res_B, C_extent=res_C,
               E_sulcus=res_E, E_cancellation_median=canc,
               F_depth=dict(center=res_F["center"], depth_w=res_F["depth_w"],
                            align=res_F["align"], **{k: res_F[k]
                                                     for k in EEG}),
               GHI_electrodes={k: v for k, v in res_GHI.items()
                               if k != "topo"},
               JK_superres={k: v for k, v in res_JK.items() if k != "topo"},
               L_budgets=res_L, runtime_s=time.time() - t0)
NUM_OUT.write_text(json.dumps(jsonable(numbers), indent=1))
print(f"saved {FIG_OUT}.pdf/.png and {NUM_OUT.name} "
      f"({time.time() - t0:.0f} s)")
