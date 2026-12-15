# %% [markdown]
# Decoding information budget paper, Figure 2: what the results look like.
#
# One realistic-but-optimistic setting, shown four ways:
#   top:    the simulation itself. Two cortical patches (states A and B), one
#           EEG trial with realistic noise, the average of 2000 trials per
#           state (with the noise-free responses), and the A - B topography
#           of the averages. Traces are low-passed at 20 Hz for display.
#   bottom: (e) information against time: d'^2 per event of five recording
#           setups (recorded spikes, LFP, ECoG, EEG 256 and 64) against the
#           recording time to reach d' = 2; (f) a sweep: EEG d'^2 against
#           channel count,
#           calibrated (α_gen = 1) and across people (α_gen = 0.5, fixed for
#           illustration); (g) a map: EEG d'^2 over channel count x patch
#           separation (median over placements).
#
# Settings (optimistic but realistic):
#   code:  two 10 mm patches, 20 mm apart along cortex, both centred on
#          exposed cortex (crowns within 2 mm of the hemisphere's envelope),
#          10 % of E cells +5 spikes/s (defaults); one event per second;
#   EEG:   wet electrodes, clean (no body branch); stage 'noise';
#   ECoG:  16 x 16 grid, 3 mm pitch, 1 mm contacts, centred between the
#          patches; LFP: one Utah array (96 contacts, 1.5 mm deep) in each
#          patch; intracranial instrument preset;
#   spikes: 1000 multi-unit sites (500 per patch, at the Utah contacts),
#          each pooling N_MUA neurons of the local population; Poisson
#          spiking only (no background modulation);
#   montages for (f, g): consumer / research caps mapped to GSN-256.
# Time to d' = 2 (84 % correct, ideal observer): setups that need more than
# one event take 4 / (d'^2 per event) events at one event per second; the
# others take the shortest window within one event: exact Poisson ideal
# observer for the spikes, exact Gaussian windowed observer
# (observers.fisher_windows, 5 ms bins, window mean unknown) for LFP/ECoG.
# Run from any folder (paths resolve against the repository), e.g. headless:
#   MPLBACKEND=Agg python papers/decbudget/figure2.py   (from the repository root)
# Output: figures/fig2.pdf (+ png) and figure2_numbers.json, next to this script.

# %%
import json
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.stats import norm

from ephysbudget import Params, viz
from ephysbudget.params import ROOT
from ephysbudget.decode import spikes
from ephysbudget.decode.observers import fisher, fisher_windows
from ephysbudget.sim import codes, intracranial as ic
from ephysbudget.sim.model import Model, SensorProblem

PAPER = ROOT / "papers" / "decbudget"
FIG_OUT = PAPER / "figures" / "fig2"          # .pdf for the paper, .png
NUM_OUT = PAPER / "figure2_numbers.json"
RADIUS, SEP = 10.0, 20.0
N_AVG = 2000          # trials per state for the averages
LOWPASS_HZ = 20.0     # display filter for the traces
MONTAGES = [("openbci8", 8), ("openbci16", 16), ("biosemi32", 32),
            ("10-10", 64), ("10-10+fp96", 96), ("biosemi128", 128),
            ("gsn256", 256)]
SEPS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
N_PLACE = 12
ALPHA_GEN = 0.5
N_UNITS, N_MUA = 1000, 5   # recorded multi-unit sites, neurons per site
SPIKE_DT = 0.5e-3          # time bins of the spike observer (s)
N_MC = 40000               # Monte Carlo trials per state (spike observer)
BIN_S, WIN_MAX = 0.005, 0.3  # windowed field observer: bins, longest window
PC_TARGET = norm.cdf(1.0)  # d' = 2 <=> 84 % correct

# colours: categorical slots 1-3 of the reference palette (validated
# all-pairs), black for the spikes, red/blue for states A/B
C_LFP, C_ECOG, C_EEG = "#257de0", "#f47230", "#00b894"
C_A, C_B = "#ec4647", "#257de0"

t0 = time.time()
p = Params()
p.sim.n_jobs = 8
m = Model(p)
a, g = m.anat, m.grid
print(m.summary())


def d2(model, code, arr=None, stage="noise"):
    return float(fisher(model.problem(stage, code, arr))[0, 0])


# %% [markdown]
# ## Placement: both patch centres on exposed cortex, 20 mm apart

# %%
exposed = ic.exposed_vertices(a)
centers = ic.exposed_pairs(a, SEP, n=1, seed=0)[0]
code = codes.patch_set(a, centers, RADIUS, params=m.p.code,
                       label=f"pair r{RADIUS:g} s{SEP:g} (exposed)")
c_mid = ic.nearest_exposed(a, a.pos[list(centers)].mean(0))
print(f"{len(exposed)} exposed ROI vertices; centres {centers}, Euclidean "
      f"{np.linalg.norm(np.diff(a.pos[list(centers)], axis=0)):.1f} mm; "
      f"grid centre {c_mid}")

# %% [markdown]
# ## (e) Budget: neurons, LFP, ECoG, EEG

# %%
ip = m.p.intracranial
grid = ic.ecog_grid(a, c_mid, ip, name="hd256")
utah = [ic.utah_array(a, c, ip, name=n) for c, n in zip(centers,
                                                        ("utahA", "utahB"))]
m_ecog = m.intracranial("ecog", grid, verbose=True)
m_lfp = m.intracranial("lfp", utah, verbose=True)

res = dict(
    neurons=float(fisher(m.problem("neur", code))[0, 0]),
    dip=float(fisher(m.problem("dip", code))[0, 0]),
    bg=float(fisher(m.problem("bg", code))[0, 0]),
    lfp=d2(m_lfp, code, m_lfp.array(["utahA", "utahB"])),
    ecog=d2(m_ecog, code),
    eeg=d2(m, code, "gsn256"),
    eeg64=d2(m, code, "10-10"))



# %% [markdown]
# ## Recorded spikes: 1000 multi-unit sites
#
# An optimistic count (a 1024-channel array; more than a few Utah arrays
# give). 500 units in each patch, spread over the Utah contacts. Each unit
# pools the spikes of N_MUA neurons drawn from the local population (E/I by
# density). A neuron codes as in the model: E cells with probability
# participating_fraction x pattern weight, nested between the two states.
# Spiking is Poisson at the baseline rates plus the code; no background
# modulation (a noiseless brain).

# %%
units = spikes.mua_units(m, code, [u.pos for u in utah], N_UNITS, N_MUA,
                        seed=3)                  # (rate, j_A, j_B)
inf_units = units[units[:, 1] != units[:, 2]]
res["spikes"] = spikes.fisher_mua(m, code, units)
tp = spikes.time_to_pc(code, units, PC_TARGET, dt=SPIKE_DT, n_mc=N_MC)
t_spikes, t_spikes_gauss = tp["t"], tp["t_gauss"]
T_grid, pc_grid = tp["T_grid"], tp["pc_grid"]
print(f"spikes: {len(units)} units, {len(inf_units)} informative, "
      f"{int(units[:, 1].sum() + units[:, 2].sum())} coding neurons; "
      f"d'^2/event {res['spikes']:.4g}; d'=2 after {t_spikes * 1e3:.1f} ms "
      f"(Gaussian approx. {t_spikes_gauss * 1e3:.1f} ms)")

# %% [markdown]
# ## LFP and ECoG within one event: the shortest window with d' = 2

# %%


def window_time(model, arr=None):
    prob = model.problem("noise", code, arr)
    D, nb = fisher_windows(prob, g, bin_s=BIN_S, max_s=WIN_MAX)
    best = D.max(1)
    j = int(np.argmax(best >= 4.0))
    assert best[j] >= 4.0, "extend WIN_MAX"
    T = (nb[j - 1] + (4.0 - best[j - 1]) / (best[j] - best[j - 1])) * BIN_S
    return float(T), float(D[j].argmax() * BIN_S)


t_lfp, start_lfp = window_time(m_lfp, m_lfp.array(["utahA", "utahB"]))
t_ecog, start_ecog = window_time(m_ecog)
t_d2 = dict(spikes=t_spikes, lfp=t_lfp, ecog=t_ecog,
            eeg=4 / res["eeg"], eeg64=4 / res["eeg64"])
assert res["eeg"] < 4 and res["eeg64"] < 4      # EEG needs several events
for k, v in res.items():
    print(f"  {k:8s} d'^2/event = {v:.4g}   d' = {np.sqrt(v):.3g}"
          + (f"   d'=2 after {t_d2[k]:.3g} s" if k in t_d2 else ""))

# %% [markdown]
# ## (f, g) EEG sweeps
#
# All codes share one temporal spectrum, so for each montage the ideal
# observer is a fixed matrix: d'^2 = g^T F g, with g the code's topography
# (F = Σ_k w_k |S_k|^2 Re Σ_k^-1). One Fisher evaluation per montage, then
# a quadratic form per code.

# %%

def info_matrix(model, code, arr):
    prob = model.problem("noise", code, arr)
    (_, S), = prob.terms
    eye = SensorProblem([(np.eye(prob.d), S)], prob.noise, prob.weights,
                        prob.array)
    return fisher(eye), prob.array


def topo(model, code, arr):
    (G, _), = model.sensor_terms(code, arr)
    return G[:, 0]


Fm = {}
for lay, n in MONTAGES:
    F, arr = info_matrix(m, code, lay)
    Fm[lay] = (F, arr)
lay0 = "10-10"
gv = topo(m, code, Fm[lay0][1])
assert np.isclose(gv @ Fm[lay0][0] @ gv, res["eeg64"], rtol=1e-8)
sweep = np.array([float(topo(m, code, Fm[l][1]) @ Fm[l][0]
                        @ topo(m, code, Fm[l][1])) for l, _ in MONTAGES])
print("channels:", dict(zip([n for _, n in MONTAGES], np.round(sweep, 4))))

heat = np.zeros((len(SEPS), len(MONTAGES), N_PLACE))
for i, s in enumerate(SEPS):
    fam = codes.patch_pair_family(a, RADIUS, s, n=N_PLACE,
                                  params=m.p.code, seed=1)
    for k, c in enumerate(fam):
        for j, (lay, _) in enumerate(MONTAGES):
            F, arr = Fm[lay]
            gv = topo(m, c, arr)
            heat[i, j, k] = gv @ F @ gv
heat_med = np.median(heat, -1)
print(f"sweeps done ({time.time() - t0:.0f} s)")

# %% [markdown]
# ## Top row: simulated EEG with realistic noise (64 channels)

# %%
lp = (g.f <= LOWPASS_HZ).astype(float)


def lowpass(x):
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * lp, n=g.n_t, axis=-1)


arr64 = m.array("10-10")
sums = np.zeros((2, arr64.n_electrodes, g.n_t))
batch = 250
for b in range(N_AVG // batch):
    X, y, prob = m.sample(code, batch, stage="noise", arr=arr64, seed=10 + b)
    ch_data = np.moveaxis(arr64.to_channels(np.moveaxis(X, 0, 1)), 1, 0)
    if b == 0:
        trial = lowpass(ch_data[0])                    # one trial, state A
        rms_trial = float(ch_data[0].std())
    for k in (0, 1):
        sums[k] += ch_data[y == k].sum(0)
mean_A, mean_B = lowpass(sums / N_AVG)
# noise-free responses pick the channel and the time shown
mean_terms = m.sensor_terms(code, arr64, contrasts=False)
true = arr64.to_channels(np.fft.irfft(
    mean_terms[0][0][:, :, None] * (mean_terms[0][1] * g.band),
    n=g.n_t, axis=-1))                                    # (n_el, 2, t)
true = lowpass(true)
dif = true[:, 0] - true[:, 1]
ch, it = np.unravel_index(np.argmax(np.abs(dif)), dif.shape)
print(f"peak A-B (noise-free) {dif[ch, it]:.2f} µV at "
      f"{arr64.labels[ch]}, t = {g.t[it]:.2f} s; single-trial RMS "
      f"{rms_trial:.1f} µV (broadband)")

# %% [markdown]
# ## Figure

# %%
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig = plt.figure(figsize=(7.2, 5.4))
top, bot = fig.subfigures(2, 1, height_ratios=[1, 1.15], hspace=0.04)
ax_c, ax_tr, ax_av, ax_tp = top.subplots(
    1, 4, gridspec_kw=dict(width_ratios=[1.15, 1, 1, 0.8], wspace=0.45))
ax_b, ax_l, ax_h = bot.subplots(
    1, 3, gridspec_kw=dict(width_ratios=[1, 1, 1.15], wspace=0.5))

# (a) cortex, patches and contacts (lateral view of the left hemisphere)
def proj(P):
    return P[:, [1, 2]] * [-1, 1]


left = np.flatnonzero(a.hemi == 0)
order = left[np.argsort(-a.pos[left, 0])]          # far (medial) first
xy = proj(a.pos[order])
shade = np.clip((-a.pos[order, 0] - 20) / 50, 0, 1)
ax_c.scatter(*xy.T, s=3, c=0.93 - 0.25 * shade, cmap="gray", vmin=0, vmax=1,
             lw=0)
for k, col in ((0, C_A), (1, C_B)):
    wk = code.patterns[k][order]
    sel = wk > 0.05
    ax_c.scatter(*xy[sel].T, s=3, c=col, alpha=0.25 + 0.75 * wk[sel], lw=0)
xy_g = proj(grid.pos)
ax_c.scatter(*xy_g.T, s=1.8, c="k", lw=0)
for u in utah:
    ax_c.scatter(*proj(u.pos.mean(0, keepdims=True)).T, s=14, marker="s",
                 facecolor="none", edgecolor="k", lw=0.8)
lo, hi = xy_g.min(0) - 6, xy_g.max(0) + 6
ax_c.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
ax_c.set_aspect("equal")
ax_c.axis("off")
for c, lab in zip(centers, "AB"):
    xyc = proj(a.pos[[c]])[0]
    ax_c.annotate(lab, xyc, xytext=(-10, 6), textcoords="offset points",
                  ha="center", fontsize=8, weight="bold",
                  color=C_A if lab == "A" else C_B)
ax_c.set_title("$\\mathbf{(A)}$ Two states: patches A, B\nECoG grid (dots), Utah (□)")

# (b) one trial (all channels) against the average at the highlighted channel
ax_tr.plot(g.t, trial.T, lw=0.3, c="0.78")
ax_tr.plot([], [], lw=0.8, c="0.65", label="one trial (64 ch)")
ax_tr.plot(g.t, mean_A[ch], lw=1.2, c=C_A,
           label=f"average of {N_AVG} ({arr64.labels[ch]})")
ax_tr.set(xlabel="time (s)", ylabel="µV", title="$\\mathbf{(B)}$ Single trial and ERP")
ax_tr.legend(frameon=False, loc="upper left", fontsize=5.5,
             handlelength=1.2)
ax_tr.set_ylim(np.array([-1, 1.35]) * np.abs(trial).max())

# (c) averages per state at the same channel, with the noise-free responses
ax_av.plot(g.t, mean_A[ch], lw=1.0, c=C_A, label="A")
ax_av.plot(g.t, mean_B[ch], lw=1.0, c=C_B, label="B")
ax_av.plot(g.t, true[ch, 0], lw=0.8, c=C_A, ls="--")
ax_av.plot(g.t, true[ch, 1], lw=0.8, c=C_B, ls="--")
ax_av.set_ylim(np.array([-1, 1]) * 1.15 * max(np.abs(mean_A[ch]).max(),
                                              np.abs(mean_B[ch]).max()))
ax_av.set(xlabel="time (s)", ylabel="µV",
          title=f"$\\mathbf{{(C)}}$ ERP of {N_AVG} trials")
ax_av.legend(frameon=False, loc="upper left", handlelength=1.2, ncol=2)
ax_av.text(0.98, 0.02, "dashed: noise-free", transform=ax_av.transAxes,
           ha="right", va="bottom", fontsize=5.5, color="0.35")

# (d) topography of the averaged difference
viz.plot_topo(m, arr64, mean_A[:, it] - mean_B[:, it], ax=ax_tp,
              cmap="RdBu_r", contours=0, sensors=False)
ax_tp.set_title(f"$\\mathbf{{(D)}}$ A − B at {g.t[it]:.2f} s\n(averages)")

# (e) information per event vs. the time it takes to use it
# (key, label, colour, marker, size, label offset (pt), alignment)
setups = [("spikes", "Spikes: 1000 units", "k", "*", 70, (0, 8), "center"),
          ("lfp", "LFP: 2 Utah arrays", C_LFP, "o", 30, (6, 5), "left"),
          ("ecog", "ECoG: 256 contacts", C_ECOG, "o", 30, (6, -6), "left"),
          ("eeg", "EEG: 256 ch", C_EEG, "o", 30, (6, 4), "left"),
          ("eeg64", "EEG: 64 ch", C_EEG, "o", 30, (-6, -5), "right")]
XL = (1e-3, 60)
# ax_b.axvspan(XL[0], 1.0, color="0.95", lw=0, zorder=0)
# ax_b.text(0.03, 0.97, "within one event", transform=ax_b.transAxes,
#           fontsize=5.5, color="0.4", ha="left", va="top")
ax_b.text(0.97, 0.97, "several events:\ntime = 4 / d′²", ha="right",
          va="top", transform=ax_b.transAxes, fontsize=5.5, color="0.4")
tt = np.geomspace(XL[0], XL[1], 20)
ax_b.plot(tt, 4 / tt, c="0.8", lw=0.8, zorder=1)
for key, lab, col, mk, sz, off, ha in setups:
    open_ = key == "eeg64"
    ax_b.scatter(t_d2[key], res[key], s=sz, marker=mk, zorder=3, lw=1.0,
                 facecolor="white" if open_ else col, edgecolor=col)
    ax_b.annotate(lab, (t_d2[key], res[key]), xytext=off,
                  textcoords="offset points", fontsize=6, ha=ha,
                  va="center")
ax_b.set(xscale="log", yscale="log", xlim=XL, ylim=(0.1, 600),
         xlabel="time to reach d′ = 2", ylabel="d′² per event",
         title="$\\mathbf{(E)}$ Information and time")
ax_b.set_xticks([1e-3, 1e-2, 1e-1, 1, 10],
               ["1 ms", "10 ms", "0.1 s", "1 s", "10 s"])
ax_b.minorticks_off()

# (f) channel count (montages on a categorical axis, as in g)
nch = np.array([n for _, n in MONTAGES])
xc = np.arange(len(MONTAGES))
ax_l.plot(xc, sweep, "-o", c=C_EEG, lw=1.2, ms=3,
          label="same person (α$_{gen}$ = 1)")
ax_l.plot(xc, ALPHA_GEN * sweep, "--o", c=C_EEG, lw=1.2, ms=3, mfc="white",
          label=f"new person (α$_{{gen}}$ = {ALPHA_GEN:g})")
ax_l.set_yscale("log")
ax_l.set_xticks(xc, [str(n) for n in nch])
ax_l.set(xlabel="EEG channels", ylabel="d′² per event",
         title="$\\mathbf{(F)}$ Sweep channel count")
ax_l.set_ylim(sweep.min() * ALPHA_GEN * 0.7, sweep.max() * 6)
ax_l.legend(frameon=False, loc="upper left", fontsize=6)

# (g) map
xe = np.arange(len(MONTAGES) + 1) - 0.5
ye = np.r_[SEPS[0] - 2.5, 0.5 * (np.array(SEPS[1:]) + SEPS[:-1]),
           SEPS[-1] + 5]
pm = ax_h.pcolormesh(xe, ye, heat_med, cmap="Blues",
                     norm=LogNorm(vmin=heat_med.min(), vmax=heat_med.max()))
cs = ax_h.contour(np.arange(len(MONTAGES)), SEPS, heat_med,
                  levels=[0.03, 0.1, 0.3], colors="k", linewidths=0.6)
ax_h.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=5.5)
ax_h.axhline(2 * RADIUS, c="0.3", ls=":", lw=0.8)
ax_h.text(-0.4, 2 * RADIUS - 0.8, "overlap ↓", ha="left", va="top",
          fontsize=5.5, color="0.15")
ax_h.set_xticks(np.arange(len(MONTAGES)), [str(n) for n in nch])
ax_h.set(xlabel="EEG channels", ylabel="patch separation (mm)",
         title="$\\mathbf{(G)}$ Channels × separation")
cb = bot.colorbar(pm, ax=ax_h, fraction=0.05, pad=0.03)
cb.set_label("d′² per event (median)", fontsize=6.5)
cb.ax.tick_params(labelsize=6)

# for ax, lab in zip([ax_c, ax_tr, ax_av, ax_tp, ax_b, ax_l, ax_h], "ABCDEFG"):
#     bb = ax.get_position()
#     dx = 0.045 if ax in (ax_c, ax_tp) else 0.075
#     ax.figure.text(bb.x0 - dx, bb.y1 + 0.075, f'({lab})', fontsize=9,
#                    weight="bold", va="bottom")

fig.savefig(FIG_OUT.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(FIG_OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")

# %% numbers for the text
numbers = dict(
    centers=list(centers), grid_center=c_mid, radius_mm=RADIUS,
    separation_mm=SEP, budget=res,
    alphas_eeg=dict(dip=res["dip"] / res["neurons"],
                    bg=res["bg"] / res["dip"],
                    sensors=res["eeg"] / res["bg"]),
    seconds_to_dprime2=t_d2,
    spikes=dict(n_units=N_UNITS, n_mua=N_MUA,
                n_informative=int(len(inf_units)),
                n_coding_neurons=int(units[:, 1].sum() + units[:, 2].sum()),
                gaussian_approx_s=t_spikes_gauss,
                T_grid_s=T_grid.tolist(), pc_grid=pc_grid.tolist()),
    windows=dict(bin_s=BIN_S, lfp_start_s=start_lfp,
                 ecog_start_s=start_ecog),
    channels=dict(zip(map(str, nch.tolist()), sweep.tolist())),
    heat_median=heat_med.tolist(), separations=SEPS,
    single_trial_rms_uV=rms_trial, n_avg_per_state=N_AVG,
    peak_diff_uV=float(dif[ch, it]), peak_channel=arr64.labels[ch],
    ecog=m_ecog.branch.summary(), lfp=m_lfp.branch.summary(),
    runtime_s=time.time() - t0)
NUM_OUT.write_text(json.dumps(numbers, indent=1))
print(f"saved {FIG_OUT}.pdf/.png and {NUM_OUT.name} "
      f"({time.time() - t0:.0f} s)")
