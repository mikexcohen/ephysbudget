"""Noise components: each a spatial covariance x its own spectrum.

Time is a periodic (circulant) event window of n_t samples at fs, so every
stationary noise is block-diagonal over rfft bins and the analytic and
sampled paths agree exactly. Conventions:

* DFT X_k = Σ_t x_t exp(-2πikt/N). A stationary process with discrete
  per-sample PSD P_k (Σ_{all k} P_k / N = variance) has E[X_k X_k^H] = N P_k.
* A one-sided physical density G(f) (unit^2/Hz) gives P_k = G(f_k) fs / 2,
  so physical densities do not depend on fs.
* d'^2 = Σ_{rfft k in band} (m_k / N) Re(Δ_k^H P_k^{-1} Δ_k), m_k the bin
  multiplicity (1 or 2): ``FreqGrid.weights``.

Components:
* shot noise [α_dip]: Poisson spiking of all local neurons at baseline
  (Campbell): per vertex, population X contributes n_X = area dens_X r_X dt
  spikes per bin, white. At the sensors (whole cortex) this is
  C_white = L diag(area) L^T times Σ_X dens_X r_X dt |P_X(f)|^2.
* background [α_bg, H3]: relative rate modulation q shared by the local
  populations (laminar profile of baseline activity), corr exp(-d/L) within
  hemisphere, PSD A_q / (f + f_knee)^β; at the sensors
  C_bg = L D C_s D L^T times A_q shape(f) |p_bg(f)|^2 with
  p_bg = Σ_X dens_X r_X dt P_X(f).
* instrument [α_noise, H2]: white + 1/f per electrode, iid.
* eps [SIM]: white numerical floor at every sensor stage.
* body noise [α_body]: topography x spectrum (sim/body.py).

Complex cross-spectra. EEG components are real (spatial covariance x a
real spectrum). Intracranial contacts see several laminar current modes
whose time courses are not in phase, so their noise has terms
C_rs psd_rs(k) with complex psd_rs: a component may carry a complex psd and
a non-symmetric C, as long as the sum over components is Hermitian at
every bin (pairs (C_rs, psd_rs) and (C_rs^T, conj psd_rs)). The per-sample
covariance of the real signals is the real part of the band sum.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from ..params import repo_path

import numpy as np
from scipy.spatial.distance import cdist

# (white µV/√Hz, 1/f density at 1 Hz µV/√Hz). Placeholders, to be justified
# from literature and device datasheets.
ELECTRODE_PRESETS = {
    "wet": (0.05, 0.5),
    "dry": (0.1, 3.0),
    "intracranial": (0.05, 0.1),
    "none": (0.0, 0.0),
}


# ---------------------------------------------------------------------------
@dataclass
class FreqGrid:
    """rfft grid of the event window, analysis band, and d'^2 weights."""
    fs: float
    n_t: int
    band_hz: tuple = (0.5, None)

    def __post_init__(self):
        self.f = np.fft.rfftfreq(self.n_t, 1.0 / self.fs)
        m = np.full(len(self.f), 2.0)
        m[0] = 1.0
        if self.n_t % 2 == 0:
            m[-1] = 1.0
        self.mult = m
        lo, hi = self.band_hz
        hi = self.fs / 2 if hi is None else hi
        self.band = (self.f >= lo) & (self.f <= hi)
        self.weights = np.where(self.band, m / self.n_t, 0.0)
        self.t = np.arange(self.n_t) / self.fs

    @property
    def F(self):
        return len(self.f)

    @property
    def dt(self):
        return 1.0 / self.fs

    def mask(self, band_hz):
        lo, hi = band_hz
        hi = self.fs / 2 if hi is None else hi
        return (self.f >= lo) & (self.f <= hi)

    def density_to_psd(self, G):
        """One-sided density (unit^2/Hz) -> per-sample discrete PSD."""
        return np.asarray(G, float) * self.fs / 2

    def f_safe(self):
        """Frequencies with the DC bin replaced by half the resolution
        (for 1/f shapes)."""
        f = self.f.copy()
        f[0] = 0.5 * self.fs / self.n_t
        return f

    def band_variance(self, psd, band_hz=None):
        """Per-sample variance of a process with discrete PSD psd (..., F)
        restricted to a band (default: the analysis band)."""
        w = self.mult / self.n_t * (self.band if band_hz is None
                                    else self.mask(band_hz))
        return (np.asarray(psd) * w).sum(-1)


# ---------------------------------------------------------------------------
@dataclass
class Component:
    """One noise component: Σ_c(k) = psd[k] * C (psd may be complex, see
    the module doc)."""
    name: str
    C: np.ndarray          # (d, d) spatial covariance (unit^2 per unit psd)
    psd: np.ndarray        # (F,) per-sample discrete PSD shape/amplitude
    group: str = ""        # 'shot', 'bg', 'instrument', 'eps', 'body'


@dataclass
class SpectralNoise:
    """Sum of components; Σ(k) = Σ_c psd_c[k] C_c (d x d per rfft bin)."""
    comps: list = field(default_factory=list)

    @property
    def d(self):
        return self.comps[0].C.shape[0]

    @property
    def is_complex(self):
        return any(np.iscomplexobj(c.psd) for c in self.comps)

    def cov(self, k):
        S = 0.0
        for c in self.comps:
            if c.psd[k] != 0:
                S = S + c.psd[k] * c.C
        return S if not np.isscalar(S) else np.zeros((self.d, self.d))

    def band_cov(self, grid: FreqGrid, groups=None):
        """Band-integrated per-sample covariance (optionally only some
        component groups)."""
        S = np.zeros((self.d, self.d), complex if self.is_complex else float)
        for c in self.comps:
            if groups is None or c.group in groups:
                S = S + grid.band_variance(c.psd) * c.C
        return S.real

    def transform(self, T):
        """Noise of T^T x (T: d x d')."""
        return SpectralNoise([Component(c.name, T.T @ c.C @ T, c.psd,
                                        c.group) for c in self.comps])

    def without(self, *groups):
        return SpectralNoise([c for c in self.comps if c.group not in groups])

    def plus(self, *comps):
        return SpectralNoise(list(self.comps) + list(comps))

    def groups(self):
        return sorted({c.group for c in self.comps})


# ---------------------------------------------------------------------------
@dataclass
class SourceNoise:
    """Dip/bg-stage noise in population-input coordinates (spike counts per
    population per vertex), on a vertex subset.

    Σ(k) = diag(nX) + psd_q[k] * U C_s U^T,  U[(X, v), v] = nX[X, v].
    Kept factored: ``m = Σ_X nX`` and the eigendecomposition of
    B = M^{1/2} C_s M^{1/2} = W diag(γ) W^T (frequency independent), which
    gives Σ(k)^{-1} in closed form (Woodbury; observers.fisher_source).
    """
    idx: np.ndarray            # vertex indices (into Anatomy)
    nX: np.ndarray             # (n_pop, n_v) shot variance per bin
    psd_q: np.ndarray          # (F,) background PSD (0 = no background)
    W: np.ndarray = None       # (n_v, r) eigenvectors of B
    gamma: np.ndarray = None   # (r,)

    @property
    def m(self):
        return self.nX.sum(0)

    @property
    def has_bg(self):
        return self.W is not None and np.any(self.psd_q != 0)


# ---------------------------------------------------------------------------
def corr_matrix(pos_a, pos_b, hemi_a, hemi_b, length_mm, interhemispheric):
    C = np.exp(-cdist(pos_a, pos_b) / length_mm)
    if not interhemispheric:
        C *= hemi_a[:, None] == hemi_b[None, :]
    return C


def bg_shape(grid: FreqGrid, bp):
    """One-sided PSD shape of the background rate modulation (1/Hz at
    amplitude 1): 1 / (f + f_knee)^β, normalized to 1 at 1 Hz."""
    f = grid.f
    return ((1.0 + bp.knee_hz) / (f + bp.knee_hz)) ** bp.exponent


def instrument_density(grid: FreqGrid, ip):
    """One-sided instrument noise density per electrode (µV^2/Hz)."""
    w0, p0 = ELECTRODE_PRESETS[ip.electrode]
    w = w0 if ip.white_uV is None else ip.white_uV
    p = p0 if ip.pink_uV is None else ip.pink_uV
    return ip.scale * (w ** 2 + p ** 2 / grid.f_safe())


class BrainNoise:
    """Shot noise and background for a source space, lead field and
    kernels; covariances on the master electrode set are cached.

    Holds the calibrated background amplitude A_q (PSD of the relative rate
    modulation q at 1 Hz, 1/Hz): total brain noise (background + whole-cortex
    shot noise) has the target RMS on GSN-256 (avg ref) in the calibration
    band. The calibration never depends on the array under study.
    """

    def __init__(self, anat, eeg, kernels, bp, grid: FreqGrid,
                 cache_dir="cache"):
        self.anat, self.eeg, self.kernels, self.bp = anat, eeg, kernels, bp
        self.grid = grid
        self.cache_dir = repo_path(cache_dir)
        pops = kernels.populations
        dens = np.array([kernels.density[X] for X in pops])
        rate = np.array([kernels.rate[X] for X in pops])
        self.drive = dens * rate * grid.dt          # spikes/bin/mm^2 per X
        self.P = kernels.dipole_tf(grid.fs, grid.n_t)        # (n_pop, F)
        # shot-noise dipole PSD per mm^2 (nAm^2/mm^2 per bin)
        self.psd_shot = (self.drive[:, None] * np.abs(self.P) ** 2).sum(0)
        # background dipole per mm^2 per unit q (nAm/mm^2)
        self.p_bg = (self.drive[:, None] * self.P).sum(0)
        self._C_white = None
        self._C_bg = None
        self.A_q = None
        self.calibrate()

    # -------------------------------------------------- master covariances
    @property
    def C_white(self):
        """L diag(area) L^T on the master set (µV^2/nAm^2 · mm^2)."""
        if self._C_white is None:
            L = self.eeg.L
            self._C_white = (L * self.anat.area) @ L.T
        return self._C_white

    @property
    def C_bg(self):
        """L D C_s D L^T on the master set at unit q (cached on disk)."""
        if self._C_bg is None:
            key = hashlib.md5(str((self.anat.key(), self.eeg.key(),
                                   self.bp.length_mm,
                                   self.bp.interhemispheric)).encode()
                              ).hexdigest()[:10]
            fname = self.cache_dir / f"bgcov_{key}.npy"
            if fname.exists():
                self._C_bg = np.load(fname)
            else:
                self._C_bg = self._compute_C_bg()
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                np.save(fname, self._C_bg)
        return self._C_bg

    def _compute_C_bg(self, block=2000):
        a = self.anat
        M = self.eeg.L * a.area[None, :]
        C = np.zeros((M.shape[0], M.shape[0]))
        for b0 in range(0, a.n, block):
            b = slice(b0, min(b0 + block, a.n))
            Cs = corr_matrix(a.pos[b], a.pos, a.hemi[b], a.hemi,
                             self.bp.length_mm, self.bp.interhemispheric)
            C += M[:, b] @ (Cs @ M.T)
        return 0.5 * (C + C.T)

    # ----------------------------------------------------------- spectra
    def psd_q(self):
        """Per-sample PSD of the relative rate modulation q (F,)."""
        return self.grid.density_to_psd(self.bp.scale * self.A_q
                                        * bg_shape(self.grid, self.bp))

    def psd_bg_dipole(self):
        """Background dipole PSD per mm^2 at unit spatial correlation."""
        return self.psd_q() * np.abs(self.p_bg) ** 2

    # ------------------------------------------------------- calibration
    def calibrate(self):
        bp, g = self.bp, self.grid
        if bp.target_rms_uV is None:
            self.A_q = bp.rel_amplitude
            return self.A_q
        gsn = self.eeg.master.gsn_idx
        n = len(gsn)
        tr_w = np.trace(self.C_white[np.ix_(gsn, gsn)]) \
            - self.C_white[np.ix_(gsn, gsn)].sum() / n
        tr_b = np.trace(self.C_bg[np.ix_(gsn, gsn)]) \
            - self.C_bg[np.ix_(gsn, gsn)].sum() / n
        v_shot = g.band_variance(self.psd_shot, bp.calib_band_hz) * tr_w / n
        shape = g.density_to_psd(bg_shape(g, bp)) * np.abs(self.p_bg) ** 2
        v_bg1 = g.band_variance(shape, bp.calib_band_hz) * tr_b / n
        target = bp.target_rms_uV ** 2
        if v_shot >= target:
            raise ValueError(f"shot noise alone ({np.sqrt(v_shot):.2f} µV) "
                             f"exceeds the calibration target")
        self.A_q = (target - v_shot) / v_bg1
        self.calib = dict(shot_rms_uV=float(np.sqrt(v_shot)),
                          bg_rms_uV=float(np.sqrt(target - v_shot)),
                          A_q=float(self.A_q),
                          q_rms=float(np.sqrt(g.band_variance(
                              g.density_to_psd(self.A_q * bg_shape(g, bp)),
                              bp.calib_band_hz))))
        return self.A_q

    # --------------------------------------------------- sensor components
    def components(self, arr, background=True):
        """Shot and background components in an array's working coords."""
        B = arr.basis
        Cw = B.T @ self.C_white[np.ix_(arr.idx, arr.idx)] @ B
        comps = [Component("shot", Cw, self.psd_shot, "shot")]
        if background and self.bp.scale > 0:
            Cb = B.T @ self.C_bg[np.ix_(arr.idx, arr.idx)] @ B
            comps.append(Component("background", Cb, self.psd_bg_dipole(),
                                   "bg"))
        return comps

    # ---------------------------------------------------- source noise
    def source_eig(self, idx):
        """Eigendecomposition of B = M^{1/2} C_s M^{1/2} on vertices idx
        (depends on geometry, rates and the correlation length only)."""
        a = self.anat
        Cs = corr_matrix(a.pos[idx], a.pos[idx], a.hemi[idx], a.hemi[idx],
                         self.bp.length_mm, self.bp.interhemispheric)
        sm = np.sqrt(self.drive.sum() * a.area[idx])
        gam, W = np.linalg.eigh(sm[:, None] * Cs * sm[None, :])
        keep = gam > gam.max() * 1e-12
        return W[:, keep], gam[keep]

    def source_noise(self, idx, background=True, eig=None):
        """SourceNoise on vertices idx (dip: background=False). ``eig``:
        precomputed source_eig(idx)."""
        nX = self.drive[:, None] * self.anat.area[idx][None, :]
        if not background or self.bp.scale == 0:
            return SourceNoise(idx, nX, np.zeros(self.grid.F))
        W, gam = self.source_eig(idx) if eig is None else eig
        return SourceNoise(idx, nX, self.psd_q(), W, gam)


def instrument_component(arr, grid, ip):
    d = arr.d
    return Component("instrument", np.eye(d),
                     grid.density_to_psd(instrument_density(grid, ip)),
                     "instrument")


def eps_component(arr, grid, eps_uV):
    return Component("eps", np.eye(arr.d),
                     np.full(grid.F, grid.density_to_psd(eps_uV ** 2)),
                     "eps")
