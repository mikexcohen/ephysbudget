"""Tagged parameters.

Every parameter carries
  * a **tag**: the hypothesis it belongs to (CODE, H1 ... H5,
    SIM), see ``framework.TAGS``;
  * a **factor**: the stage of the information budget it acts on (ℑ, α_dip,
    α_bg, α_proj, α_chan, α_noise, α_body, α_clean, α_gen, η, or '—' for
    numerical settings), see ``framework.FACTORS``;
  * a unit and a docstring.

``describe(Params())`` prints everything grouped
by tag (or by factor), ``by_tag(p)`` gives a dict for labelling sweeps.

Units used throughout: mm, s, nAm, µV, Hz; noise densities in µV/√Hz.
(The kernel code works internally in µm, ms, nA·µm and converts at its
boundary.)
"""
from __future__ import annotations

import copy
from pathlib import Path
from dataclasses import dataclass, field, fields, asdict, replace
from typing import Optional

from .framework import TAGS, FACTOR_NAMES


ROOT = Path(__file__).resolve().parents[1]


def repo_path(path):
    """Relative paths (cache_dir, model_dir) are relative to the repository
    root, so scripts can run from any folder (e.g. papers/*/analyses)."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def P(default, tag, factor, doc, unit=""):
    """Tagged dataclass field (immutable default)."""
    assert tag in TAGS, f"unknown tag {tag}"
    assert factor in FACTOR_NAMES, f"unknown factor {factor}"
    return field(default=default,
                 metadata=dict(tag=tag, factor=factor, doc=doc, unit=unit))


def PF(factory, tag, factor, doc, unit=""):
    """Tagged dataclass field (mutable default via factory)."""
    assert tag in TAGS, f"unknown tag {tag}"
    assert factor in FACTOR_NAMES, f"unknown factor {factor}"
    return field(default_factory=factory,
                 metadata=dict(tag=tag, factor=factor, doc=doc, unit=unit))


# ---------------------------------------------------------------------------
@dataclass
class CodeParams:
    """Rate code (the default code format) and where codes may live.  [CODE]

    Participating neurons raise their rate by ``delta_rate`` with a shared
    Gaussian time course. Synchrony: each participating neuron follows the
    shared course with its own fixed latency offset, SD ``jitter_sd_s``
    (spike count conserved). Individual neurons keep the sharp profile (ℑ is
    unaffected), the population rate is smeared (this loss is in α_dip).
    """
    delta_rate: float = P(5.0, "CODE", "ℑ",
                          "peak rate increase of participating neurons",
                          "spikes/s")
    participating_fraction: dict = PF(lambda: dict(E=0.1, I=0.0), "CODE", "ℑ",
                                      "fraction of each presynaptic population "
                                      "under a fully active vertex that carries "
                                      "the code (I recruitment is a hidden "
                                      "lever: per spike, I kernels are much "
                                      "larger than E kernels)")
    profile_center_s: float = P(0.5, "CODE", "ℑ",
                                "center of the rate bump within the 1 s "
                                "event window", "s")
    profile_sd_s: float = P(0.08, "CODE", "ℑ",
                            "SD of the rate bump (FWHM ~190 ms)", "s")
    jitter_sd_s: float = P(0.01, "CODE", "α_dip",
                           "per-neuron latency jitter around the shared "
                           "profile (0 = perfect synchrony)", "s")
    events_per_s: float = P(1.0, "CODE", "ℑ",
                            "decisions/events per second of data; per-event "
                            "information x events_per_s = rate", "1/s")
    taper_mm: float = P(10.0, "CODE", "ℑ",
                        "width of the cosine taper at patch borders. Sharp "
                        "edges make dip-level information depend on mesh "
                        "resolution; keep >= ~3x vertex spacing", "mm")
    roi_labels: tuple = P(("precentral-lh", "postcentral-lh",
                           "parsopercularis-lh"), "CODE", "ℑ",
                          "aparc labels whose union is the ROI where codes "
                          "may live (ventral sensorimotor + IFG, left)")
    roi_zmax_mm: float = P(40.0, "CODE", "ℑ",
                           "keep ROI vertices below this z (fsaverage/MNI "
                           "coordinates): the ventral part of SMC", "mm")


# ---------------------------------------------------------------------------
@dataclass
class KernelParams:
    """Spike -> transmembrane-current transfer via LFPykernels.  [H1]

    Default network: the E/I ball-and-stick example network of LFPykernels
    (Hagen et al. 2022). With full laminar CSD access the kernels do not
    change dip-level information (see observers.fisher_source); they act on
    α_proj through the dipole collapse. Baseline rates set the shot noise.
    """
    biophys: str = P("passive", "H1", "α_proj",
                     "'passive' (pas only) or 'frozen' (passive-frozen "
                     "Hay-2011 channels)")
    Vrest: float = P(-65.0, "H1", "α_proj", "linearization potential", "mV")
    g_eff: bool = P(True, "H1", "α_proj",
                    "account for synaptic conductance load on the membrane "
                    "time constant (LFPykernels option)")
    network_overrides: dict = PF(dict, "H1", "α_proj",
                                 "entries overriding kernels.default_network()"
                                 " (same keys)")
    baseline_rate: dict = PF(lambda: dict(E=2.3, I=4.9), "H1", "α_dip",
                             "baseline rates of the local populations: set "
                             "the intrinsic shot noise (Campbell), the "
                             "background's laminar profile, g_eff, and the "
                             "Poisson variance used for ℑ", "spikes/s")
    csd_edges_um: tuple = P((-500.0, 1300.0, 100.0), "SIM", "—",
                            "(start, stop, step) of the laminar CSD depth "
                            "bins relative to the mean soma depth. Must "
                            "cover the cells (E: -215 to +1015 µm around "
                            "the soma, soma depth SD 75 µm), or current "
                            "leaks out of the profile", "µm")
    dt_ms: float = P(2 ** -4, "SIM", "—", "NEURON time step", "ms")
    tau_ms: float = P(50.0, "SIM", "—", "kernel duration", "ms")
    model_dir: str = P("cache/models", "SIM", "—",
                       "where hoc/mod files are fetched to and compiled")


# ---------------------------------------------------------------------------
@dataclass
class BackgroundParams:
    """Ongoing background brain activity.  [H3]

    A relative rate modulation q(x, t) shared by the local populations
    (laminar profile of baseline network activity, rank 1 in depth),
    correlated over cortex as exp(-d/L) (Euclidean, within hemisphere), with
    one-sided PSD ∝ 1/(f + f_knee)^exponent. Its amplitude is calibrated so
    that total brain noise (background + whole-cortex shot noise) has
    ``target_rms_uV`` on the full GSN-256 montage (average reference) in
    ``calib_band_hz``. The calibration never depends on the array studied.
    """
    target_rms_uV: Optional[float] = P(15.0, "H3", "α_bg",
                                       "RMS of total brain noise on GSN-256 "
                                       "(avg ref) in calib_band_hz (close "
                                       "to resting EEG; decbudget paper, "
                                       "Figure 6A-B). None: use "
                                       "rel_amplitude directly", "µV")
    calib_band_hz: tuple = P((1.0, 40.0), "H3", "α_bg",
                             "band for the RMS calibration", "Hz")
    rel_amplitude: float = P(1.0, "H3", "α_bg",
                             "PSD of q at 1 Hz (only used if target_rms_uV "
                             "is None)", "1/Hz")
    scale: float = P(1.0, "H3", "α_bg",
                     "multiplies the calibrated background PSD amplitude "
                     "(for sweeps; 0 switches the background off)")
    length_mm: float = P(10.0, "H3", "α_bg",
                         "spatial correlation length, corr = exp(-d/L)",
                         "mm")
    exponent: float = P(1.0, "H3", "α_bg",
                        "PSD ∝ 1/(f + f_knee)^exponent (rate modulation; "
                        "the scalp spectrum is additionally shaped by the "
                        "kernels)")
    knee_hz: float = P(1.0, "H3", "α_bg", "knee frequency", "Hz")
    interhemispheric: bool = P(False, "H3", "α_bg",
                               "allow correlation across hemispheres")


# ---------------------------------------------------------------------------
@dataclass
class HeadParams:
    """Anatomy and volume conduction.  [H1]"""
    source: str = P("fsaverage", "SIM", "—",
                    "'fsaverage' (template MRI, downloads on first use) or "
                    "'sphere' (synthetic folded cortex in a 3-shell sphere; "
                    "tests and development only)")
    spacing: str = P("ico5", "SIM", "—",
                     "source-space resolution: ico3/ico4/ico5 (fsaverage "
                     "ico5 ~ 20k sources, ~2.5 mm spacing)")
    conductivity: tuple = P((0.3, 0.006, 0.3), "H1", "α_proj",
                            "brain / skull / scalp conductivities (3-layer "
                            "BEM)", "S/m")
    bem_ico: int = P(4, "SIM", "—",
                     "BEM surface resolution if a new BEM must be built "
                     "(non-default conductivities)")
    mindist_mm: float = P(5.0, "SIM", "—",
                          "drop sources closer than this to the inner skull",
                          "mm")
    sphere_n_points: int = P(3000, "SIM", "—",
                             "points on the full synthetic sphere (upper ~60% "
                             "kept as cortex)")
    sphere_radius_mm: float = P(70.0, "H1", "α_proj",
                                "mean radius of the synthetic cortex", "mm")
    sphere_fold_amp_mm: float = P(6.0, "H1", "α_proj",
                                  "radial amplitude of synthetic folds", "mm")
    sphere_fold_freq: float = P(3.0, "H1", "α_proj",
                                "synthetic folds per unit coordinate")


# ---------------------------------------------------------------------------
@dataclass
class ArrayParams:
    """Actual recording array.  [H1]

    EEG arrays are subsets of the GSN-HydroCel-256 master montage (plus
    optional EOG/EMG reference electrodes). See arrays.LAYOUTS.
    """
    layout: str = P("10-10", "H1", "α_chan",
                    "named layout ('gsn256', '10-10' (64), '10-20' (19), "
                    "'muse', 'emotiv14', 'openbci8', 'openbci16', "
                    "'biosemi32', 'biosemi128', 'n<k>' = k electrodes "
                    "spread by farthest-point sampling, '<layout>+fp<k>' = "
                    "a layout extended to k electrodes)")
    extra_electrodes: tuple = P((), "H1", "α_chan",
                                "extra named electrodes added to the layout, "
                                "e.g. EOG references ('IO1', 'LO1', ...)")


# ---------------------------------------------------------------------------
@dataclass
class InstrumentParams:
    """Instrument noise: white amplifier + 1/f electrode-skin noise.  [H2]

    One-sided PSD per electrode: white_uV^2 + pink_uV^2 * (1 Hz / f).
    Independent across electrodes. Presets (sim/noise.ELECTRODE_PRESETS)
    are placeholders to be justified from literature and datasheets.
    """
    electrode: str = P("wet", "H2", "α_noise",
                       "preset: 'wet' (gel, research), 'dry' (consumer), "
                       "'intracranial', or 'none'")
    white_uV: Optional[float] = P(None, "H2", "α_noise",
                                  "white amplifier noise density "
                                  "(None: preset)", "µV/√Hz")
    pink_uV: Optional[float] = P(None, "H2", "α_noise",
                                 "1/f electrode noise density at 1 Hz "
                                 "(None: preset)", "µV/√Hz")
    scale: float = P(1.0, "H2", "α_noise",
                     "multiplies the instrument noise PSD (sweeps; 0 = off)")


# ---------------------------------------------------------------------------
@dataclass
class IntracranialParams:
    """ECoG and LFP branches: column placement, near-field volume conductor,
    contact layouts, instrument preset.  [H1; H2; SIM]

    Intracranial potentials are computed from the laminar current profiles
    of the kernels (all multipoles, not only the dipole), in a homogeneous
    conductor; an ECoG grid's insulating backing is an insulating plane at
    the contacts (method of images, potentials x2). The reference is
    distant (ideal, potential 0) and has its own instrument noise.
    """
    soma_depth_mm: float = P(1.1, "H1", "α_proj",
                             "mean soma depth of the kernel populations "
                             "below the pial surface (places the laminar "
                             "current profile in the cortex)", "mm")
    conductivity: float = P(0.3, "H1", "α_proj",
                            "homogeneous tissue conductivity seen by "
                            "intracranial contacts", "S/m")
    ecog_backing: bool = P(True, "H1", "α_proj",
                           "ECoG grids have an insulating backing at the "
                           "contacts (method of images: potentials x2)")
    ecog_gap_mm: float = P(0.5, "H1", "α_chan",
                           "contact surface above the pia (arachnoid, CSF)",
                           "mm")
    ecog_bridge_mm: float = P(3.0, "H1", "α_chan",
                              "an ECoG sheet rests on the highest pia within "
                              "this radius of each point, so it bridges "
                              "sulci narrower than about twice this (one "
                              "contact pitch: the sheet is taut between "
                              "contacts)", "mm")
    ecog_shape: tuple = P((16, 16), "H1", "α_chan",
                          "ECoG grid rows x columns")
    ecog_pitch_mm: float = P(3.0, "H1", "α_chan",
                             "ECoG contact spacing (center to center)", "mm")
    ecog_diam_mm: float = P(1.0, "H1", "α_chan",
                            "ECoG contact diameter (potential averaged over "
                            "the disc)", "mm")
    utah_side: int = P(10, "H1", "α_chan",
                       "Utah array: contacts per side (corners dropped: "
                       "10 -> 96 contacts)")
    utah_pitch_mm: float = P(0.4, "H1", "α_chan", "Utah array spacing", "mm")
    utah_depth_mm: float = P(1.5, "H1", "α_chan",
                             "Utah array tip depth below the pia", "mm")
    laminar_n: int = P(32, "H1", "α_chan", "laminar probe: contacts")
    laminar_spacing_mm: float = P(0.1, "H1", "α_chan",
                                  "laminar probe: contact spacing", "mm")
    electrode: str = P("intracranial", "H2", "α_noise",
                       "instrument-noise preset for intracranial contacts "
                       "(noise.ELECTRODE_PRESETS); InstrumentParams.scale, "
                       "white_uV and pink_uV still apply")
    near_radius_mm: float = P(10.0, "SIM", "—",
                              "vertices within this distance of a contact "
                              "are integrated over their mesh support "
                              "(beyond: a 7-point disc rule). Converged at "
                              "10 mm on fsaverage (ECoG +0.2 % at 14 mm; "
                              "-22 % at 4 mm)", "mm")
    quad_min_mm: float = P(0.04, "SIM", "—",
                           "finest quadrature spacing on the cortical sheet "
                           "near contacts", "mm")
    quad_max_mm: float = P(0.5, "SIM", "—",
                           "coarsest quadrature spacing in the near zone",
                           "mm")
    mode_tol: float = P(1e-4, "SIM", "—",
                        "laminar current profiles are represented by their "
                        "leading depth modes (singular values above "
                        "mode_tol x the largest)")
    dense_ecog_pitch_mm: float = P(1.0, "SIM", "—",
                                   "dense virtual ECoG array: spacing of "
                                   "points on the draped sheet", "mm")
    dense_ecog_margin_mm: float = P(5.0, "SIM", "—",
                                    "dense ECoG array extends this far "
                                    "beyond the grids", "mm")
    dense_lfp_pitch_mm: float = P(0.2, "SIM", "—",
                                  "dense virtual LFP array: lateral spacing "
                                  "around each probe", "mm")
    dense_lfp_margin_mm: float = P(0.4, "SIM", "—",
                                   "dense LFP array: lateral margin around "
                                   "each probe", "mm")
    dense_lfp_depths_mm: tuple = P((-0.4, 0.0, 0.4), "SIM", "—",
                                   "dense LFP array: depth offsets from the "
                                   "probe's contacts (Utah: tip depth; "
                                   "laminar: every contact)", "mm")


# ---------------------------------------------------------------------------
@dataclass
class BodyParams:
    """Body branch (EEG): body noise, topographies, cleaning.  [H3]

    Body components are fixed scalp topographies x time courses, added at
    the electrodes. Code-related body signal is a property of the Code
    (Code.body); body noise and cleaning are set here. Topographies are
    parametric placeholders (sim/body.py).
    """
    noise_rms_uV: dict = PF(lambda: dict(blink=20.0, heog=8.0,
                                         emg_frontalis=3.0,
                                         emg_temporalis_l=4.0,
                                         emg_temporalis_r=4.0,
                                         emg_neck=3.0),
                            "H3", "α_body",
                            "RMS of code-unrelated body activity at the "
                            "component's peak electrode (placeholders)",
                            "µV")
    noise_scale: float = P(1.0, "H3", "α_body",
                           "multiplies all body-noise PSDs (0 = off)")
    cleaning: tuple = P(("blink", "heog", "emg_frontalis",
                         "emg_temporalis_l", "emg_temporalis_r", "emg_neck"),
                        "H3", "α_clean",
                        "body components projected out before storage "
                        "(empty = raw, consumer pipeline; all = research "
                        "pipeline)")


# ---------------------------------------------------------------------------
@dataclass
class SubjectParams:
    """Perturbed template subjects for α_gen.  [H5]"""
    n_subjects: int = P(12, "H5", "α_gen", "number of perturbed subjects")
    cap_rotation_sd_deg: float = P(3.0, "H5", "α_gen",
                                   "SD of cap rotation about each head axis",
                                   "deg")
    code_shift_sd_mm: float = P(5.0, "H5", "α_gen",
                                "SD of the code's displacement along cortex "
                                "(per subject)", "mm")
    skull_cond_sd_log: float = P(0.2, "H5", "α_gen",
                                 "SD of log skull conductivity (each subject "
                                 "needs its own BEM; 0 = template)")
    seed: int = P(1, "SIM", "—", "seed for subject generation")


# ---------------------------------------------------------------------------
@dataclass
class DecoderParams:
    """Empirical decoders.  [H4]"""
    decoder: str = P("lda", "H4", "η",
                     "'lda' (shrinkage LDA) or 'logreg'")
    n_bins: int = P(10, "H4", "η",
                    "window means per channel used as features")
    cv_folds: int = P(5, "H4", "η", "cross-validation folds")
    train_seconds: tuple = P((10, 30, 100, 300, 1000, 3000), "H4", "η",
                             "training data for learning curves (seconds of "
                             "recording, all classes together)", "s")
    n_test_per_class: int = P(1000, "SIM", "—",
                              "held-out events per class for scoring")


# ---------------------------------------------------------------------------
@dataclass
class SimParams:
    """Numerical settings.  [SIM]"""
    fs: float = P(1000.0, "SIM", "—", "sampling rate", "Hz")
    trial_s: float = P(1.0, "SIM", "—",
                       "event window (periodic/circulant)", "s")
    band_hz: tuple = P((0.5, None), "SIM", "—",
                       "analysis band applied at every stage incl. ℑ "
                       "(None = Nyquist). 0.5 Hz drops the DC bin (trial "
                       "mean), which real recordings lose to drift and "
                       "high-pass filtering", "Hz")
    n_dense_scalp: int = P(1000, "SIM", "—",
                           "extra scalp points of the dense virtual EEG "
                           "array (on top of GSN-256 and reference "
                           "electrodes); raise until Ceil stops changing")
    dense_tol: float = P(1e-3, "SIM", "—",
                         "truncated range(L) basis for dense arrays: drop "
                         "directions whose brain-signal power is below "
                         "dense_tol x the eps floor power")
    eps_uV: float = P(1e-3, "SIM", "—",
                      "white numerical floor on every sensor stage "
                      "(keeps noise-free dense arrays well posed; always "
                      "on, like shot noise)", "µV/√Hz")
    dip_margin_mm: float = P(30.0, "SIM", "—",
                             "dip/bg observers see the ROI plus this margin",
                             "mm")
    dim_threshold: float = P(1.0, "SIM", "—",
                             "a latent dimension is recoverable if its "
                             "Fisher eigenvalue (d'^2 per unit latent per "
                             "event) exceeds this")
    seed: int = P(0, "SIM", "—", "base random seed")
    cache_dir: str = P("cache", "SIM", "—",
                       "cached forward models, kernels, covariances")
    n_jobs: int = P(4, "SIM", "—", "parallel jobs (MNE forward)")


# ---------------------------------------------------------------------------
@dataclass
class Params:
    code: CodeParams = field(default_factory=CodeParams)
    kernel: KernelParams = field(default_factory=KernelParams)
    background: BackgroundParams = field(default_factory=BackgroundParams)
    head: HeadParams = field(default_factory=HeadParams)
    array: ArrayParams = field(default_factory=ArrayParams)
    instrument: InstrumentParams = field(default_factory=InstrumentParams)
    intracranial: IntracranialParams = field(
        default_factory=IntracranialParams)
    body: BodyParams = field(default_factory=BodyParams)
    subjects: SubjectParams = field(default_factory=SubjectParams)
    decoder: DecoderParams = field(default_factory=DecoderParams)
    sim: SimParams = field(default_factory=SimParams)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        kw = {}
        for f in fields(cls):
            grp_cls = type(getattr(cls(), f.name))
            kw[f.name] = grp_cls(**d.get(f.name, {}))
        return cls(**kw)

    def copy(self):
        return copy.deepcopy(self)

    def with_(self, **groups):
        """Copy with group fields replaced, e.g.
        ``p.with_(background=dict(scale=0.5), sim=dict(fs=500))``."""
        new = self.copy()
        for g, kw in groups.items():
            setattr(new, g, replace(getattr(new, g), **kw))
        return new


def iter_params(params: Params):
    """Yield (group, name, value, tag, factor, unit, doc) for every field."""
    for gf in fields(params):
        group = getattr(params, gf.name)
        for f in fields(group):
            md = f.metadata
            yield (gf.name, f.name, getattr(group, f.name), md["tag"],
                   md["factor"], md["unit"], md["doc"])


def describe(params: Params = None, by="tag", show_doc=False):
    """Print parameters grouped by hypothesis tag (by='tag') or by budget
    factor (by='factor')."""
    params = params or Params()
    rows = list(iter_params(params))
    key = 3 if by == "tag" else 4
    order = list(TAGS) if by == "tag" else list(FACTOR_NAMES)
    for k in order:
        sel = [r for r in rows if r[key] == k]
        if not sel:
            continue
        print(f"\n[{k}]")
        for group, name, value, tag, factor, unit, doc in sel:
            u = f" {unit}" if unit else ""
            other = factor if by == "tag" else tag
            print(f"  {group}.{name} = {value!r}{u}   ({other})")
            if show_doc:
                print(f"      {doc}")


def by_tag(params: Params):
    """{tag: {'group.name': value}} (for labelling sweeps and budgets)."""
    out = {t: {} for t in TAGS}
    for group, name, value, tag, *_ in iter_params(params):
        out[tag][f"{group}.{name}"] = value
    return out


def label(params: Params, group, name):
    """'group.name [TAG, factor]' for figure titles and legends."""
    for g, n, _, tag, factor, unit, _ in iter_params(params):
        if g == group and n == name:
            u = f" ({unit})" if unit else ""
            return f"{g}.{n}{u} [{tag}, {factor}]"
    raise KeyError(f"{group}.{name}")
