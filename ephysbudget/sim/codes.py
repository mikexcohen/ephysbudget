"""Codes: the independent variable.   [CODE]

A ``Code`` is whatever is to be decoded (a cognitive operation, a mental or
emotional state, a sleep stage, an intended movement, inner speech). It
holds:

* the alternatives: ``patterns`` (n_alt, n_src) participation in [0, 1]
  for a discrete code (pair or multiclass), or K latent patterns for a
  latent code with Gaussian prior ``prior_cov``;
* the rate-code parameters (``params``: a CodeParams);
* ``body``: code-related body signal per body component (µV at the
  component's peak electrode, per alternative / latent);
* ``meta``: how it was generated (for placement families and relocation).

**Rate code (default format).** Under a vertex with participation w, a
fraction ``participating_fraction[X] * w`` of population X raises its rate
by Δr with the shared profile s(t); each neuron has a fixed latency offset
(SD ``jitter_sd_s``), so single neurons keep the sharp profile and the
population rate is smeared: S_pop(f) = S(f) exp(-2π^2 f^2 σ_j^2).
Within a vertex the *same* neurons participate whenever both alternatives
include it (nested sets), so for neurons with uniform rank u:
ξ_alt = 1[u < w_alt(v)].

**One Fisher engine.** Everything downstream is linear in the code, so a
code is reduced to K contrasts (discrete: alternative k vs alternative 0,
K = n_alt - 1; latent: the K patterns). Stage observers return a K x K
Fisher/Gram matrix; a pair is K = 1 with F = d'^2.

Extending: a new code format subclasses ``Code`` and overrides
``source_terms`` (population-input response, separable terms),
``fisher_neural`` (its neural-level information ℑ) and, if needed, ``mean_terms``
(per-alternative means for the trial sampler).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.cluster.vq import kmeans2

from ..params import CodeParams


# ---------------------------------------------------------------------------
@dataclass
class SourceTerm:
    """One separable term of a response at the population-input level:
    spikes per bin of population X at vertex v for contrast k =
        area[v] * W[k, v] * g[X] * U(f)        (rfft of the waveform)
    W (K, n_src), g (n_pop,) neurons per mm^2 per unit pattern, U (F,)
    spikes per neuron per bin (spectrum)."""
    W: np.ndarray
    g: np.ndarray
    U: np.ndarray


@dataclass
class Code:
    patterns: np.ndarray
    kind: str = "discrete"                 # 'discrete' | 'latent'
    params: CodeParams = field(default_factory=CodeParams)
    prior_cov: np.ndarray = None
    body: dict = field(default_factory=dict)
    label: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.patterns = np.atleast_2d(np.asarray(self.patterns, float))
        if self.kind not in ("discrete", "latent"):
            raise ValueError(self.kind)
        if self.kind == "discrete" and self.n_alt < 2:
            raise ValueError("a discrete code needs >= 2 alternatives")
        if self.kind == "latent" and self.prior_cov is None:
            self.prior_cov = np.eye(self.K)

    # ------------------------------------------------------------ shape
    @property
    def n_alt(self):
        return self.patterns.shape[0]

    @property
    def K(self):
        return self.n_alt - 1 if self.kind == "discrete" else self.n_alt

    @property
    def events_per_s(self):
        return self.params.events_per_s

    def contrasts(self):
        """(K, n_src) linear contrasts of the patterns."""
        W = self.patterns
        return W[1:] - W[0] if self.kind == "discrete" else W

    def support(self):
        return np.flatnonzero((self.patterns > 0).any(0))

    def with_(self, **rate_params):
        """Copy with changed rate-code parameters (CodeParams fields)."""
        new = copy.copy(self)
        new.params = replace(self.params, **rate_params)
        return new

    def with_body(self, **amplitudes):
        """Copy with code-related body signal, e.g. with_body(blink=[0, 5])
        (µV at the component's peak electrode, per alternative/latent)."""
        new = copy.copy(self)
        new.body = dict(self.body)
        for k, v in amplitudes.items():
            v = np.asarray(v, float)
            if v.shape != (self.n_alt,):
                raise ValueError(f"body[{k}] needs {self.n_alt} values")
            new.body[k] = v
        return new

    # ---------------------------------------------------------- timing
    def profile(self, grid):
        """Sharp rate profile s(t) (peak 1), periodic in the window."""
        p = self.params
        t = grid.t
        d = (t - p.profile_center_s + grid.n_t / grid.fs / 2) \
            % (grid.n_t / grid.fs) - grid.n_t / grid.fs / 2
        return np.exp(-0.5 * (d / p.profile_sd_s) ** 2)

    def spectra(self, grid):
        """(S, S_pop): rfft of the sharp profile and of the population
        profile (latency jitter as a Gaussian low-pass)."""
        S = np.fft.rfft(self.profile(grid))
        S_pop = S * np.exp(-2 * np.pi ** 2 * grid.f ** 2
                           * self.params.jitter_sd_s ** 2)
        return S, S_pop

    def pop_profile(self, grid):
        return np.fft.irfft(self.spectra(grid)[1], n=grid.n_t)

    def g(self, kernels):
        """(n_pop,) participating neurons per mm^2 per unit pattern."""
        fr = self.params.participating_fraction
        return np.array([kernels.density[X] * fr.get(X, 0.0)
                         for X in kernels.populations])

    # --------------------------------------------------------- responses
    def source_terms(self, kernels, grid):
        """Population-input response of the K contrasts (list of
        SourceTerm)."""
        _, S_pop = self.spectra(grid)
        U = self.params.delta_rate * grid.dt * S_pop
        return [SourceTerm(self.contrasts(), self.g(kernels), U)]

    def mean_terms(self, kernels, grid):
        """Per-alternative mean responses (for sampling): SourceTerms with
        W = patterns (n_alt, n_src)."""
        _, S_pop = self.spectra(grid)
        U = self.params.delta_rate * grid.dt * S_pop
        return [SourceTerm(self.patterns, self.g(kernels), U)]

    # --------------------------------------------------------------- ℑ
    def neuron_gram(self, area):
        """(K, K) Σ_v area_v E[ξ_k ξ_l](v): mm^2 of 'fully participating'
        cortex shared by contrasts k and l (nested neuron sets)."""
        sup = self.support()
        W = self.patterns[:, sup]
        a = area[sup]
        if self.kind == "latent":
            G = np.minimum(W[:, None, :], W[None, :, :])
        else:
            w0 = W[0]
            Wk = W[1:]
            mn = np.minimum(Wk[:, None, :], Wk[None, :, :])
            G = (mn - np.minimum(Wk, w0)[:, None, :]
                 - np.minimum(Wk, w0)[None, :, :] + w0)
        return (G * a).sum(-1)

    def fisher_neural(self, anat, kernels, grid):
        """Neural-level Fisher matrix per event: Poisson spike trains of all
        coding neurons, Gaussian approximation with baseline-rate variance
        (the same approximation as the shot noise downstream, so the budget
        obeys the data-processing inequality exactly), in the analysis
        band. Uses the sharp single-neuron profile."""
        S, _ = self.spectra(grid)
        dr = self.params.delta_rate * grid.dt
        per_neuron_bin = (grid.weights * np.abs(dr * S) ** 2).sum()
        c = 0.0
        for X, gX in zip(kernels.populations, self.g(kernels)):
            if gX > 0:
                c += gX * per_neuron_bin / (kernels.rate[X] * grid.dt)
        return c * self.neuron_gram(anat.area)

    # ---------------------------------------------------------- report
    def describe(self):
        p = self.params
        d = dict(label=self.label, kind=self.kind, n_alt=self.n_alt,
                 K=self.K, delta_rate=p.delta_rate,
                 participating_fraction=dict(p.participating_fraction),
                 profile_sd_s=p.profile_sd_s, jitter_sd_s=p.jitter_sd_s,
                 events_per_s=p.events_per_s,
                 body={k: v.tolist() for k, v in self.body.items()})
        d.update({k: v for k, v in self.meta.items()
                  if np.isscalar(v) or isinstance(v, (list, tuple))})
        return d

    # -------------------------------------------------------- relocation
    def relocated(self, anat, displacement_mm):
        """Same code moved along cortex by a 3D displacement (subjects,
        α_gen). Only for generated codes that record their centers.

        Each center goes to the vertex nearest its displaced position among
        the vertices within geodesic distance 1.5 |displacement| (+ one
        vertex spacing), so a center never jumps across a sulcus to the
        opposite bank. For patch pairs, the second center is then re-chosen
        at the original geodesic separation from the moved first center,
        nearest to its own displaced position, so the pair's geometry
        (separation, overlap) is preserved."""
        gen = self.meta.get("generator")
        if gen not in GENERATORS:
            raise NotImplementedError(f"cannot relocate code from {gen!r}")
        disp = np.asarray(displacement_mm, float)
        lim = 1.5 * np.linalg.norm(disp) + anat.spacing_mm
        centers = [_move_along_cortex(anat, c, disp, lim)
                   for c in self.meta["centers"]]
        if gen == "patch_pair" and self.meta["separation_mm"] > 0:
            a0, b0 = self.meta["centers"]
            shift = anat.pos[centers[0]] - anat.pos[a0]
            centers[1] = _partner_near(anat, centers[0],
                                       self.meta["separation_mm"],
                                       anat.pos[b0] + shift)
        elif gen == "patch_pair":
            centers[1] = centers[0]
        W = np.vstack([patch(anat, c, self.meta["radius_mm"],
                             self.meta["taper_mm"]) for c in centers])
        if gen == "patch_vs_null":
            W = np.vstack([np.zeros(anat.n), W])
        new = copy.copy(self)
        new.patterns = W
        new.meta = dict(self.meta, centers=centers)
        return new


def _move_along_cortex(anat, c, disp, limit_mm):
    """Vertex nearest pos[c] + disp within geodesic distance limit_mm of c."""
    d = anat.geodesic_from(c, limit=limit_mm)
    cand = np.flatnonzero(np.isfinite(d))
    target = anat.pos[c] + disp
    return int(cand[np.argmin(np.linalg.norm(anat.pos[cand] - target,
                                             axis=1))])


def _partner_near(anat, c, separation_mm, target, tol_mm=1.5):
    """Vertex at geodesic distance ~separation from c, nearest to target."""
    d = anat.geodesic_from(c, limit=separation_mm + 5 * tol_mm)
    cand = np.flatnonzero(np.abs(d - separation_mm) <= tol_mm)
    if len(cand) == 0:
        fin = np.flatnonzero(np.isfinite(d))
        cand = fin[[np.argmin(np.abs(d[fin] - separation_mm))]]
    return int(cand[np.argmin(np.linalg.norm(anat.pos[cand] - target,
                                             axis=1))])


# ---------------------------------------------------------------------------
# spatial patterns
def patch(anat, center, radius_mm, taper_mm=10.0):
    """Contiguous patch around vertex ``center`` (geodesic distance).
    1 inside radius - taper/2, cosine ramp of width taper_mm to 0, so the
    area-weighted extent ~ radius. Smooth borders keep dip-level
    information mesh-independent (taper >= ~3x vertex spacing)."""
    rmax = radius_mm + taper_mm / 2
    d = anat.geodesic_from(center, limit=rmax * 1.01)
    if taper_mm > 0:
        x = np.clip((d - (radius_mm - taper_mm / 2)) / taper_mm, 0, 1)
        w = 0.5 * (1 + np.cos(np.pi * x))
    else:
        w = (d <= radius_mm).astype(float)
    w[~np.isfinite(d)] = 0.0
    return w


def overlap(w_a, w_b, area):
    """Area-weighted Dice overlap of two patterns (0..1)."""
    inter = (area * np.minimum(w_a, w_b)).sum()
    return 2 * inter / max((area * (w_a + w_b)).sum(), 1e-12)


def _partner(anat, c, separation_mm, rng, tol_mm=1.5):
    """ROI vertex at geodesic distance ~separation from c (random among
    candidates)."""
    if separation_mm == 0:
        return int(c)
    d = anat.geodesic_from(c, limit=separation_mm + 5 * tol_mm)
    roi = anat.roi_idx
    cand = roi[np.abs(d[roi] - separation_mm) <= tol_mm]
    if len(cand) == 0:
        cand = roi[[np.nanargmin(np.abs(np.where(np.isfinite(d[roi]),
                                                 d[roi], np.inf)
                                        - separation_mm))]]
    return int(rng.choice(cand))


def patch_pair(anat, radius_mm=10.0, separation_mm=15.0, center=None,
               params=None, seed=0, label=None):
    """Binary code: two equal patches whose centers are separation_mm apart
    along cortex (overlap decreases with separation). Center defaults to the
    ROI center."""
    params = params or CodeParams()
    rng = np.random.default_rng(seed)
    ca = anat.roi_center() if center is None else int(center)
    cb = _partner(anat, ca, separation_mm, rng)
    W = np.vstack([patch(anat, c, radius_mm, params.taper_mm)
                   for c in (ca, cb)])
    return Code(W, "discrete", params,
                label=label or f"pair r{radius_mm:g} s{separation_mm:g}",
                meta=dict(generator="patch_pair", centers=[ca, cb],
                          radius_mm=radius_mm, separation_mm=separation_mm,
                          taper_mm=params.taper_mm))


def patch_vs_null(anat, radius_mm=10.0, center=None, params=None,
                  label=None):
    """Binary code: one patch active vs nothing (detection)."""
    params = params or CodeParams()
    c = anat.roi_center() if center is None else int(center)
    w = patch(anat, c, radius_mm, params.taper_mm)
    return Code(np.vstack([np.zeros_like(w), w]), "discrete", params,
                label=label or f"detect r{radius_mm:g}",
                meta=dict(generator="patch_vs_null", centers=[c],
                          radius_mm=radius_mm, taper_mm=params.taper_mm))


def patch_set(anat, centers, radius_mm=10.0, kind="discrete", params=None,
              label=None):
    """Multiclass (one patch per class) or latent (one patch per latent)
    code from a list of centers."""
    params = params or CodeParams()
    W = np.vstack([patch(anat, c, radius_mm, params.taper_mm)
                   for c in centers])
    return Code(W, kind, params,
                label=label or f"{kind}{len(centers)} r{radius_mm:g}",
                meta=dict(generator="patch_set", centers=list(map(int,
                                                                  centers)),
                          radius_mm=radius_mm, taper_mm=params.taper_mm))


def latent_patches(anat, K, radius_mm=None, params=None, seed=0):
    """K-dim latent code: tapered patches at k-means centers of the ROI.
    Default radius tiles the ROI: sqrt(ROI area / (K π))."""
    params = params or CodeParams()
    idx = anat.roi_idx
    cent, _ = kmeans2(anat.pos[idx], K, seed=seed, minit="++")
    centers = [int(idx[np.argmin(np.linalg.norm(anat.pos[idx] - c, axis=1))])
               for c in cent]
    if radius_mm is None:
        radius_mm = float(np.sqrt(anat.area[idx].sum() / (K * np.pi)))
    code = patch_set(anat, centers, radius_mm, "latent", params,
                     label=f"latent K={K} r{radius_mm:.1f}")
    code.meta["seed"] = seed
    return code


def sparse(anat, fraction, n_alt=2, params=None, seed=0):
    """Salt-and-pepper participation of a fraction of ROI vertices per
    alternative (sharp by construction: mesh-dependent at the dip stage)."""
    params = params or CodeParams()
    rng = np.random.default_rng(seed)
    roi = anat.roi_idx
    W = np.zeros((n_alt, anat.n))
    for a in range(n_alt):
        W[a, rng.choice(roi, int(round(fraction * len(roi))),
                        replace=False)] = 1.0
    return Code(W, "discrete", params, label=f"sparse {fraction:g}",
                meta=dict(generator="sparse", fraction=fraction, seed=seed))


GENERATORS = ("patch_pair", "patch_vs_null", "patch_set")


# ---------------------------------------------------------------------------
# placement families: results are distributions over code locations
def random_centers(anat, n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.choice(anat.roi_idx, size=n, replace=n > len(anat.roi_idx))


def patch_pair_family(anat, radius_mm, separation_mm, n=20, params=None,
                      seed=0):
    """n patch pairs with random first centers in the ROI."""
    rng = np.random.default_rng(seed)
    out = []
    for i, c in enumerate(random_centers(anat, n, seed)):
        code = patch_pair(anat, radius_mm, separation_mm, center=c,
                          params=params, seed=int(rng.integers(1 << 31)))
        code.meta["placement"] = i
        out.append(code)
    return out


def patch_vs_null_family(anat, radius_mm, n=20, params=None, seed=0):
    out = []
    for i, c in enumerate(random_centers(anat, n, seed)):
        code = patch_vs_null(anat, radius_mm, center=c, params=params)
        code.meta["placement"] = i
        out.append(code)
    return out
