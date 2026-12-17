# ephysbudget

How much information about neural states is *physically* recoverable from electrophysiological recordings (EEG, ECoG, LFP), and how close do decoders get?

The paper is published on [Arvix](https://arxiv.org/abs/2612.25541), and the pdf is here in the repo.

How it works:
- Ground-truth neural codes are simulated as rate codes in biophysically grounded populations.
- They are turned into transmembrane currents with LFPykernels (Hagen et al. 2022) and projected to the sensors: dipoles through a BEM head model for EEG, the full laminar current profiles (near field) for ECoG grids and intracortical (Utah, laminar) arrays.
- They are corrupted with intrinsic shot noise, background brain activity, instrument noise and body signals (EMG, eye movements), and optionally cleaned.
- Ideal observers then measure how much of the code survives each stage, and empirical decoders measure how much of that is realized.
- Each stage's loss is a factor α in an information budget; the paper in `papers/decbudget/` defines them (`Framework.svg` is the diagram).

## Layout

```
ephysbudget/                  repository root
├── pyproject.toml            pip install -e .
├── LICENSE                   BSD 3-Clause
├── Framework.svg             diagram of the framework (Figure 1 of the paper)
├── requirements.txt
├── ephysbudget/              the package
│   ├── params.py             tagged parameters (hypothesis tag + factor), describe()
│   ├── framework.py          stage / factor / tag names, colours, Budget dataclass
│   ├── viz.py                plotting helpers (headless)
│   ├── sim/                  simulation: code -> currents -> measurements
│   │   ├── codes.py          Code (independent variable), patterns, placement families, ℑ
│   │   ├── kernels.py        TransferKernels (LFPykernels: dipole + laminar CSD probes)
│   │   ├── anatomy.py        source space (fsaverage / sphere), ROI, distances
│   │   ├── arrays.py         GSN-256 master, layouts, dense arrays, ref-free coords
│   │   ├── modalities.py     EEG forward model (BEM)
│   │   ├── intracranial.py   ECoG / LFP: contacts, near-field forward model, noise
│   │   ├── noise.py          frequency grid, shot / background / instrument / eps, calibration
│   │   ├── body.py           body topographies, body signal and noise, cleaning
│   │   ├── subjects.py       perturbed subjects for α_gen
│   │   └── model.py          Model: stage problems, Switches, trial sampler
│   └── decode/
│       ├── information.py    d'^2 <-> bits, accuracy, AUC, data needed, dB
│       ├── observers.py      Fisher engine (all stages), feature-restricted and windowed observers, α_gen
│       ├── decoders.py       empirical decoders, learning curves, η, FeatureSim
│       ├── cognitive.py      cognitive noise: exact ideal observer and linear decoder
│       ├── spikes.py         recorded spikes (multi-unit sites)
│       ├── superres.py       inferring unrecorded EEG channels with ZUNA (optional)
│       └── budget.py         budget() and Shapley attribution
├── tests/                    fast tests on a synthetic sphere head; slow ones (-m slow) on fsaverage
├── analyses/smoke.py         whole-chain checks on fsaverage (~90 s)
├── papers/decbudget/         the framework paper: figure2.py ... figure9.py, figureN_numbers.json, figures/
├── figures/                  outputs of analyses/ (git-ignored)
└── cache/                    downloads and cached computations (git-ignored)
```

Paths inside the package resolve against the repository root (`params.repo_path`), so scripts run from any folder.

## Setup

Python 3.10 or later (the paper used 3.12); NEURON needs a C compiler to build the model's mechanisms.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install zuna   # optional: ZUNA (Figure 3J-K)
python -m pytest -q tests            # fast tests: synthetic sphere head, toy kernels (~2 min)
python -m pytest -q tests -m slow    # real LFPy kernels and fsaverage
```

First real run (`Model()`):
- It downloads the fsaverage template (~200 MB, via MNE, from osf.io) into `cache/mne_data`.
- It downloads the ball-and-stick morphologies and mod files from the LFPykernels GitHub repository into `cache/models` and compiles them with `nrnivmodl`. This needs a C compiler; the result is cached.
- It computes and caches:
  - the kernels (seconds);
  - the source space (~10 min, because the inner-skull distance check runs a dummy forward);
  - the forward model for the master set: 256 GSN + 6 reference electrodes + 2000 scalp points (~2 min);
  - the whole-cortex background covariance.
- Later loads take ~2 s.

Keep `cache/mne_data` and `cache/models` when clearing the cache; everything else in `cache/` can be regenerated.

Use `Model.sphere()` for the synthetic head with toy kernels (no downloads; for development and tests only).

## Reproducing the paper

Each figure of the framework paper has a script in `papers/decbudget/` (`# %%` cells, also runnable headless). Run from the repository root:

```bash
MPLBACKEND=Agg python papers/decbudget/figure3.py
```

Each script writes `figures/figN.pdf` (+ png) and `figureN_numbers.json` (the numbers quoted in the paper) next to itself, and caches its sections in `cache/figureN/`; delete a section's file to recompute it, and re-rendering from the cache takes seconds. Notes:
- Run `figure3.py` first: Figures 5 and 7–9 use its electrode order (`cache/figure3/GHI_electrodes.pkl`).
- Figure 3J–K needs ZUNA (optional install above) and is slow on CPU (about 39 h with 6 cores); its section runs after the one the other figures need.
- Figure 6 downloads 30 resting recordings of the PhysioNet EEG Motor Movement/Imagery dataset (via MNE) to `cache/figure6/eegbci`.
- Approximate first-run times on 8 cores are in the paper's Methods ("Figure specifics"); the scripts use `n_jobs = 8`.

## Quick start

```python
from ephysbudget import Params
from ephysbudget.sim.model import Model, Switches
from ephysbudget.sim import codes
from ephysbudget.decode.budget import budget, attribution

m = Model(Params())                                   # fsaverage, real kernels
code = codes.patch_pair(m.anat, radius_mm=10, separation_mm=15, params=m.p.code)
b = budget(m, code)                                   # default array: 10-10 (64 ch)
print(b)                                              # d'^2/event, bits/s, αs in dB per stage
budget(m, code, arr="muse")                           # another layout
budget(m.with_(instrument=dict(electrode="dry")), code)
budget(m, code.with_(jitter_sd_s=0.03))               # change the code
attribution(m, code)                                  # Shapley shares of the ceiling loss

from ephysbudget.sim import intracranial as ic
c0, c1 = code.meta["centers"]
me = m.intracranial("ecog", ic.ecog_grid(m.anat, c0, m.p.intracranial))
ml = m.intracranial("lfp", [ic.utah_array(m.anat, c0, m.p.intracranial, "uA"),
                            ic.utah_array(m.anat, c1, m.p.intracranial, "uB")])
budget(me, code, stages=("neur", "dip", "bg", "chan", "noise", "ceil"))
budget(ml, code, arr=ml.array(["uA", "uB"]))         # 'proj' builds the dense array (minutes)
```

## Conventions and units

- **Units:** mm, s, nAm, µV; lead field in µV/nAm. The kernel code works internally in µm, ms and nA·µm and converts at its boundary.
- **Default sampling:** fs = 1 kHz, 1 s trials, `events_per_s` = 1. The analysis band (default 0.5 Hz to Nyquist, which drops the DC bin) applies at every stage, including ℑ (the neural level, stage `neur`).
- **Measures:** d′² internally (per event and per second), bits per event and per second for reporting (never converted from summed d′²). αs are shown in dB.
- **Noise levels:** specified as physical densities, independent of fs.
  - Instrument noise is white + 1/f electrode noise in µV/√Hz, with presets per electrode type (wet, dry, intracranial).
  - Total brain noise (background + shot noise) is calibrated once on the full GSN-256 montage.
  - A white numerical floor ε (`SimParams.eps_uV`) is present at every sensor stage.
- **Sources:** normal to the cortical surface, with the kernels' apical axis mapped to the outward normal.
- **Intracranial arrays:** contacts placed relative to cortex (`ecog_grid`, `utah_array`, `laminar_probe`), referenced to a distant ideal reference with its own noise. Built per code placement; near-field forwards are cached.
- **EEG arrays:** subsets of the GSN-HydroCel-256 master montage. Dense virtual arrays are always supersets of the actual arrays. Data are handled in reference-free coordinates (an orthonormal basis orthogonal to the all-ones vector). These carry exactly the information of referenced data without rank deficiency.
- **Independent variable:** the `Code` object (`sim/codes.py`).
- **Parameters:** every parameter carries a hypothesis tag (CODE, H1–H5, SIM) and a factor; `describe(Params())` prints them grouped.

## License

The code is released under the BSD 3-Clause License (`LICENSE`). The morphology and mechanism files of the LFPykernels example network (GPL-3.0) are downloaded at run time into `cache/models` and are not part of this repository. The paper's PDF, when added to `papers/decbudget/`, keeps its own copyright and license.
