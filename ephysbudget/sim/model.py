"""Observation models per stage, factor switches, trial sampler.

``Model`` ties together anatomy, kernels, the modality's forward model,
brain noise (shot + background, calibrated), instrument noise and the body
branch. ``Model.problem(stage, code, array, switches)`` returns what the
ideal observer at that stage sees:

  neur   NeuronProblem   ℑ: closed-form Poisson Fisher matrix of the code
  dip    SourceProblem   population inputs near the ROI + local shot noise
  bg     SourceProblem   + background
  proj   SensorProblem   dense virtual array, shot + background (+ eps)
  chan   SensorProblem   actual array, same noise
  noise  SensorProblem   + instrument noise
  body   SensorProblem   + body signal and body noise (EEG)
  ceil   SensorProblem   cleaned before storage (EEG)

The dip/bg stages observe the laminar CSD; with linearly independent
population CSD profiles (checked: ``kernels.csd_condition``) that is exactly
equivalent to observing population spike counts per vertex, which is what
SourceProblem represents.

``Switches`` set factors to their ideal values (background off, instrument
off, dense array, no cleaning, no body noise) for ablation / Shapley
attribution. Shot noise and the eps floor are never switched off.

Modalities. A Model is EEG by default. ``Model.intracranial('ecog' |
'lfp', arrays)`` returns a Model of the same brain (anatomy, kernels,
calibrated background) observed by intracranial contacts
(sim/intracranial.py); its sensor stages use that branch, and 'ceil'
equals 'noise' (no body branch).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

import numpy as np

from ..params import Params
from .anatomy import Anatomy
from .arrays import Array, truncated_basis
from .body import Body
from .codes import Code, SourceTerm
from .intracranial import Intracranial
from .kernels import TransferKernels
from .modalities import EEG
from .noise import (FreqGrid, BrainNoise, SpectralNoise, SourceNoise,
                    instrument_component, eps_component)


# ---------------------------------------------------------------------------
@dataclass
class Switches:
    """Factor switches; defaults = the realistic setting."""
    background: bool = True     # False: background amplitude -> 0   [α_bg]
    instrument: bool = True     # False: instrument noise -> 0       [α_noise]
    dense: bool = False         # True: actual channels -> dense     [α_chan]
    cleaning: bool = True       # False: no cleaning before storage  [α_clean]
    body_noise: bool = True     # False: body noise -> 0             [α_body]
    body_signal: bool = True    # False: code-related body signal off

    IDEAL = dict(background=False, instrument=False, dense=True,
                 cleaning=False, body_noise=False)

    def ideal(self, *names):
        """Copy with the named factors at their ideal values."""
        return replace(self, **{n: self.IDEAL[n] for n in names})


@dataclass
class NeuronProblem:
    F: np.ndarray
    stage: str = "neur"


@dataclass
class SourceProblem:
    terms: list                  # [SourceTerm] restricted to noise.idx
    area: np.ndarray             # (n_v,) vertex areas
    noise: SourceNoise
    weights: np.ndarray          # (F,) d'^2 weights incl. band
    stage: str = "dip"


@dataclass
class SensorProblem:
    terms: list                  # [(G (d, K), spectrum (F,))]
    noise: SpectralNoise
    weights: np.ndarray
    array: Array
    basis: np.ndarray = None     # (d_arr, d) cleaning basis (None = I)
    stage: str = "chan"
    info: dict = field(default_factory=dict)

    @property
    def d(self):
        return self.noise.d


# ---------------------------------------------------------------------------
class Model:
    """Everything needed to evaluate a code at every stage."""

    def __init__(self, params: Params = None, anatomy: Anatomy = None,
                 kernels: TransferKernels = None, eeg: EEG = None,
                 A_q=None, _reuse=None):
        p = params or Params()
        self.p = p
        cache = p.sim.cache_dir
        self.grid = FreqGrid(p.sim.fs, int(round(p.sim.trial_s * p.sim.fs)),
                             tuple(p.sim.band_hz))
        self.anat = anatomy or Anatomy.from_params(p.head, p.code, cache,
                                                   p.sim.n_jobs)
        self.kernels = kernels or TransferKernels.load_or_compute(p.kernel,
                                                                  cache)
        self.eeg = eeg or EEG.from_params(self.anat, p.head, p.sim)
        bg = p.background
        if A_q is not None:
            bg = replace(bg, target_rms_uV=None, rel_amplitude=A_q)
        self.brain = BrainNoise(self.anat, self.eeg, self.kernels, bg,
                                self.grid, cache) if _reuse is None \
            else _reuse
        self.body = Body(self.eeg.master, p.body, self.grid)
        self.branch = None              # Intracranial branch (None = EEG)
        self._dense = None
        self._eig_cache = {}
        self._roi_near = None
        self._P = self.brain.P                       # (n_pop, F)

    # ------------------------------------------------------- convenience
    @classmethod
    def sphere(cls, params: Params = None, toy_kernels=True, **kw):
        """Synthetic sphere head (tests/development); toy kernels by
        default."""
        p = (params or Params()).copy()
        p.head.source = "sphere"
        kern = TransferKernels.toy(rate=p.kernel.baseline_rate) \
            if toy_kernels else None
        return cls(p, kernels=kern, **kw)

    def with_(self, **groups):
        """New Model with changed parameter groups, reusing whatever is
        unaffected (anatomy, kernels, forward model, brain noise).
        Example: m.with_(background=dict(scale=0.1), instrument=dict(
        electrode='dry'))."""
        p = self.p.with_(**groups)
        same_head = p.head == self.p.head and p.code.roi_labels == \
            self.p.code.roi_labels and p.code.roi_zmax_mm == \
            self.p.code.roi_zmax_mm
        same_kern = p.kernel == self.p.kernel or self.kernels.meta.get("toy")
        same_grid = p.sim.fs == self.p.sim.fs and \
            p.sim.trial_s == self.p.sim.trial_s and \
            p.sim.band_hz == self.p.sim.band_hz
        same_dense = same_head and p.sim.n_dense_scalp == \
            self.p.sim.n_dense_scalp and p.sim.dense_tol == \
            self.p.sim.dense_tol and p.sim.eps_uV == self.p.sim.eps_uV
        reuse = self.brain if (same_head and same_kern and same_grid
                               and p.background == self.p.background) \
            else None
        new = Model(p, anatomy=self.anat if same_head else None,
                    kernels=self.kernels if same_kern else None,
                    eeg=self.eeg if same_head else None, _reuse=reuse)
        if reuse is None and same_head and same_kern and same_grid:
            # share cached master covariances when only amplitudes change
            if (p.background.length_mm == self.p.background.length_mm and
                    p.background.interhemispheric ==
                    self.p.background.interhemispheric):
                new.brain._C_bg = self.brain._C_bg
                new.brain._C_white = self.brain._C_white
                new.brain.calibrate()
        if same_dense and reuse is not None:
            new._dense = self._dense
        if same_head and same_kern:
            new._eig_cache = self._eig_cache     # keyed by idx and L
            if p.sim.dip_margin_mm == self.p.sim.dip_margin_mm:
                new._roi_near = self._roi_near
        if self.branch is not None:
            b = self.branch
            same_branch = (same_head and same_kern and same_grid
                           and p.intracranial == self.p.intracranial
                           and p.background.length_mm ==
                           self.p.background.length_mm
                           and p.background.interhemispheric ==
                           self.p.background.interhemispheric)
            new.branch = b if same_branch else Intracranial(
                b.modality, new.anat, new.kernels, new.grid, [b.contacts],
                p.intracranial, p.background, p.sim.cache_dir, b.verbose)
            new._dense = self._dense if (same_branch and same_dense
                                         and reuse is not None) else None
        return new

    def for_subject(self, eeg: EEG):
        """Same brain (background amplitude fixed to the template's
        calibration), different forward model (perturbed subject)."""
        if self.branch is not None:
            raise NotImplementedError("subjects are EEG-only so far")
        return Model(self.p, anatomy=self.anat, kernels=self.kernels,
                     eeg=eeg, A_q=self.brain.A_q)

    # -------------------------------------------------------- modalities
    @property
    def modality(self):
        return "eeg" if self.branch is None else self.branch.modality

    @property
    def has_body(self):
        return self.branch is None and self.eeg.has_body

    def intracranial(self, modality, arrays, verbose=False):
        """The same brain seen by intracranial contacts.

        modality: 'ecog' or 'lfp'; arrays: Contacts (e.g.
        intracranial.ecog_grid / utah_array / laminar_probe), one or a
        list; each becomes a named array (``m.array(name)``)."""
        if not isinstance(arrays, (list, tuple)):
            arrays = [arrays]
        new = Model(self.p, anatomy=self.anat, kernels=self.kernels,
                    eeg=self.eeg, _reuse=self.brain)
        new._eig_cache = self._eig_cache
        new._roi_near = self._roi_near
        new.branch = Intracranial(modality, self.anat, self.kernels,
                                  self.grid, arrays, self.p.intracranial,
                                  self.p.background, self.p.sim.cache_dir,
                                  verbose)
        return new

    def summary(self):
        c = getattr(self.brain, "calib", {})
        branch = [] if self.branch is None else [self.branch.summary()]
        return "\n".join([
            self.anat.summary(), self.eeg.summary()] + branch + [
            self.kernels.summary(),
            f"grid: fs={self.grid.fs:g} Hz, n_t={self.grid.n_t}, band "
            f"{self.p.sim.band_hz}, {self.grid.band.sum()} bins",
            f"brain noise (GSN-256 avg ref, {self.p.background.calib_band_hz}"
            f" Hz): shot {c.get('shot_rms_uV', np.nan):.3g} µV, background "
            f"{c.get('bg_rms_uV', np.nan):.3g} µV, q RMS "
            f"{c.get('q_rms', np.nan):.3g} (relative rate modulation)"])

    # ------------------------------------------------------------ arrays
    def array(self, layout=None, extra=None) -> Array:
        if self.branch is not None:
            return self.branch.array(layout)
        layout = self.p.array.layout if layout is None else layout
        extra = self.p.array.extra_electrodes if extra is None else extra
        return self.eeg.array(layout, extra)

    def dense(self) -> Array:
        """Dense virtual array in a truncated range(L) basis (cached)."""
        if self._dense is None:
            arr = (self.eeg.dense(self.p.sim.n_dense_scalp)
                   if self.branch is None else self.branch.dense())
            C = sum(self.grid.band_variance(c.psd) * c.C
                    for c in self._brain_components(arr)).real
            eps_var = self.grid.band_variance(
                np.full(self.grid.F, self.grid.density_to_psd(
                    self.p.sim.eps_uV ** 2)))
            self._dense = truncated_basis(arr, C, eps_var,
                                          self.p.sim.dense_tol)
        return self._dense

    def _resolve_array(self, arr):
        if arr is None:
            return self.array()
        if isinstance(arr, str):
            return self.dense() if arr == "dense" else self.array(arr)
        return arr

    # ----------------------------------------------------------- signals
    def dipole_spectrum(self, term: SourceTerm):
        """(F,) dipole per mm^2 of fully participating cortex (nAm)."""
        return (term.g[:, None] * self._P).sum(0) * term.U

    def sensor_terms(self, code: Code, arr: Array, contrasts=True,
                     body=True):
        """[(G (d, K), spectrum (F,))] at the sensors (µV)."""
        terms = code.source_terms(self.kernels, self.grid) if contrasts \
            else code.mean_terms(self.kernels, self.grid)
        if self.branch is not None:
            return self.branch.signal_terms(terms, arr, self.anat.area)
        Lr = self.eeg.lead(arr)
        out = [(Lr @ (term.W * self.anat.area).T, self.dipole_spectrum(term))
               for term in terms]
        if body:
            out += self.body.signal_terms(code, arr, contrasts)
        return out

    def source_idx(self, code: Code):
        """Vertices seen by the dip/bg observers: ROI plus the margin
        (code-independent, so the background factorization is computed once
        per model); extended only if a code reaches beyond it."""
        if self._roi_near is None:
            self._roi_near = self.anat.near(self.anat.roi,
                                            self.p.sim.dip_margin_mm)
        sup = code.support()
        if np.isin(sup, self._roi_near).all():
            return self._roi_near
        m = self.anat.roi.copy()
        m[sup] = True
        return self.anat.near(m, self.p.sim.dip_margin_mm)

    def _brain_components(self, arr, background=True):
        """Shot noise and background at an array's working coordinates."""
        if self.branch is None:
            return self.brain.components(arr, background=background)
        bg = background and self.p.background.scale > 0
        return self.branch.brain_components(
            arr, self.brain.psd_q() if bg else None)

    def _instrument_components(self, arr):
        if self.branch is None:
            return [instrument_component(arr, self.grid, self.p.instrument)]
        ip = replace(self.p.instrument, electrode=self.p.intracranial.electrode)
        return self.branch.instrument_components(arr, self.grid, ip)

    def _source_noise(self, idx, background):
        if not background or self.p.background.scale == 0:
            return self.brain.source_noise(idx, False)
        bp = self.p.background
        key = (hashlib.md5(idx.tobytes()).hexdigest(), bp.length_mm,
               bp.interhemispheric)
        if key not in self._eig_cache:
            self._eig_cache[key] = self.brain.source_eig(idx)
        return self.brain.source_noise(idx, True, self._eig_cache[key])

    # ---------------------------------------------------------- problems
    def problem(self, stage, code: Code, arr=None, sw: Switches = None):
        sw = sw or Switches()
        g = self.grid
        if stage == "neur":
            return NeuronProblem(code.fisher_neural(self.anat, self.kernels, g))
        if stage in ("dip", "bg"):
            idx = self.source_idx(code)
            terms = [SourceTerm(t.W[:, idx], t.g, t.U)
                     for t in code.source_terms(self.kernels, g)]
            noise = self._source_noise(idx, stage == "bg" and sw.background)
            return SourceProblem(terms, self.anat.area[idx], noise,
                                 g.weights, stage)
        if stage == "proj":
            arr = self.dense()
        else:
            arr = self.dense() if sw.dense else self._resolve_array(arr)
        comps = self._brain_components(arr, background=sw.background)
        comps.append(eps_component(arr, g, self.p.sim.eps_uV))
        body = stage in ("body", "ceil") and self.has_body
        terms = self.sensor_terms(code, arr, body=body and sw.body_signal)
        if stage in ("noise", "body", "ceil") and sw.instrument:
            comps += self._instrument_components(arr)
        if body and sw.body_noise:
            comps += self.body.noise_components(arr)
        noise = SpectralNoise(comps)
        info = dict(array=arr.describe(), modality=self.modality)
        if stage == "ceil" and body and sw.cleaning and self.p.body.cleaning:
            B = self.body.cleaning_basis(arr)
            return SensorProblem([(B.T @ G, s) for G, s in terms],
                                 noise.transform(B), g.weights, arr, B,
                                 stage, info)
        if stage not in ("proj", "chan", "noise", "body", "ceil"):
            raise ValueError(f"unknown stage {stage!r}")
        return SensorProblem(terms, noise, g.weights, arr, None, stage, info)

    def stages(self):
        return ("neur", "dip", "bg", "proj", "chan", "noise") + \
            (("body", "ceil") if self.has_body else ("ceil",))

    # ----------------------------------------------------------- sampler
    def sample(self, code: Code, n, stage="ceil", arr=None,
               sw: Switches = None, seed=None, z=None):
        """Simulated events at a sensor stage, band-pass filtered to the
        analysis band.

        Discrete codes: n events per alternative, labels y in 0..n_alt-1.
        Latent codes: n events with z ~ N(0, Σz) (or given z (n, K)); y = z.
        Returns X (n_events, d, n_t) in the problem's working coordinates
        (ref-free, cleaned for 'ceil'), y, and the SensorProblem (use
        problem.array.to_channels(problem.basis @ x) for channel data)."""
        sw = sw or Switches()
        rng = np.random.default_rng(self.p.sim.seed if seed is None
                                    else seed)
        prob = self.problem(stage, code, arr, sw)
        g = self.grid
        band = g.band
        B = np.eye(prob.array.d) if prob.basis is None else prob.basis
        body = stage in ("body", "ceil") and sw.body_signal and \
            self.has_body
        means = [(B.T @ G, s * band) for G, s in
                 self.sensor_terms(code, prob.array, contrasts=False,
                                   body=body)]
        if code.kind == "discrete":
            y = np.repeat(np.arange(code.n_alt), n)
            coef = np.eye(code.n_alt)[y]                    # (N, n_alt)
        else:
            y = (rng.multivariate_normal(np.zeros(code.K), code.prior_cov, n)
                 if z is None else np.asarray(z))
            coef = y
        mu_f = sum(np.einsum("na,da,f->ndf", coef, G, s) for G, s in means)
        X = np.fft.irfft(mu_f, n=g.n_t, axis=-1)
        X += sample_noise(prob.noise, g, len(coef), rng)
        return X, y, prob


def sample_noise(noise: SpectralNoise, grid: FreqGrid, n, rng):
    """(n, d, n_t) circulant Gaussian noise, band-pass filtered."""
    if noise.is_complex:
        return _sample_noise_binwise(noise, grid, n, rng)
    N, F = grid.n_t, grid.F
    real_bins = _real_bins(grid)
    out = np.zeros((n, noise.d, N))
    for c in noise.comps:
        lam, V = np.linalg.eigh(0.5 * (c.C + c.C.T))
        keep = lam > lam.max() * 1e-12
        S = V[:, keep] * np.sqrt(lam[keep])
        amp = np.sqrt(N * np.maximum(c.psd, 0)) * grid.band
        xi = (rng.standard_normal((n, S.shape[1], F))
              + 1j * rng.standard_normal((n, S.shape[1], F))) / np.sqrt(2)
        xi[..., real_bins] = rng.standard_normal((n, S.shape[1],
                                                  real_bins.sum()))
        x = np.fft.irfft(xi * amp, n=N, axis=-1)
        out += np.einsum("dr,nrt->ndt", S, x)
    return out


def _real_bins(grid):
    real_bins = np.zeros(grid.F, bool)
    real_bins[0] = True
    if grid.n_t % 2 == 0:
        real_bins[-1] = True
    return real_bins


def _sample_noise_binwise(noise, grid, n, rng):
    """Complex cross-spectra (intracranial): factor the full d x d
    cross-spectral matrix at every in-band bin."""
    N, d = grid.n_t, noise.d
    real_bins = _real_bins(grid)
    Xf = np.zeros((n, d, grid.F), complex)
    for k in np.flatnonzero(grid.band):
        S = noise.cov(k)
        S = 0.5 * (S + np.conj(S.T))
        if real_bins[k]:
            S = S.real
        lam, V = np.linalg.eigh(S)
        A = V * np.sqrt(np.clip(lam, 0, None))
        if real_bins[k]:
            xi = rng.standard_normal((n, d))
        else:
            xi = (rng.standard_normal((n, d))
                  + 1j * rng.standard_normal((n, d))) / np.sqrt(2)
        Xf[:, :, k] = np.sqrt(N) * xi @ A.T
    return np.fft.irfft(Xf, n=N, axis=-1)
