"""Body branch (EEG): scalp topographies x time courses.   [H3]

Body signals are added directly at the electrodes as fixed topographies
times time courses; there is no body forward model. Components:
* code-related body signal B: amplitude per alternative (Code.body), with
  the code's population time course;
* body noise: code-unrelated activity of each component, with its own
  spectrum (EOG low-pass, EMG broadband above ~20 Hz) and RMS.

The topographies here are **parametric placeholders**: exp(-d/λ) around an
anchor point defined relative to the fiducials (blink, frontalis,
temporalis, neck) or a left-right difference (horizontal EOG). They are
defined on every master position (GSN-256, reference electrodes, dense
scalp points). Replace ``TEMPLATES`` / ``topography`` with published ICA
templates when available.

Cleaning projects out a chosen set of topographies (template regression)
from the array data; ``cleaning_basis`` returns an orthonormal basis of
what is kept.
"""
from __future__ import annotations

import numpy as np

from .noise import Component

# anchor: (fiducial, offset mm in head frame); 'pair' = (+anchor, -anchor2)
TEMPLATES = {
    "blink": dict(anchors=[("nasion", (0.0, -15.0, -25.0), 1.0)],
                  length_mm=45.0, spectrum="eog"),
    "heog": dict(anchors=[("nasion", (-45.0, -20.0, -20.0), 1.0),
                          ("nasion", (45.0, -20.0, -20.0), -1.0)],
                 length_mm=35.0, spectrum="eog"),
    "emg_frontalis": dict(anchors=[("nasion", (0.0, -5.0, 45.0), 1.0)],
                          length_mm=35.0, spectrum="emg"),
    "emg_temporalis_l": dict(anchors=[("lpa", (5.0, 15.0, 35.0), 1.0)],
                             length_mm=30.0, spectrum="emg"),
    "emg_temporalis_r": dict(anchors=[("rpa", (-5.0, 15.0, 35.0), 1.0)],
                             length_mm=30.0, spectrum="emg"),
    "emg_neck": dict(anchors=[("center", (0.0, -95.0, -20.0), 1.0)],
                     length_mm=40.0, spectrum="emg"),
}


def spectrum_shape(kind, f):
    """One-sided PSD shape (dimensionless)."""
    f = np.asarray(f, float)
    if kind == "eog":
        return 1.0 / (1.0 + (f / 2.0) ** 2)
    if kind == "emg":
        lo, hi = 20.0, 150.0
        return (f / lo) ** 4 / (1 + (f / lo) ** 4) / (1 + (f / hi) ** 2)
    raise ValueError(kind)


def _norm_constant(kind):
    """∫_0^500 Hz shape df (fixed physical band, independent of fs)."""
    f = np.arange(0.05, 500.0, 0.1)
    return float(spectrum_shape(kind, f).sum() * 0.1)


def topography(master, name):
    """(n_master,) topography normalized to peak |1| over GSN-256."""
    spec = TEMPLATES[name]
    fid = dict(master.fiducials)
    fid["center"] = 0.5 * (fid["lpa"] + fid["rpa"])
    t = np.zeros(master.n)
    for anchor, off, sign in spec["anchors"]:
        p = fid[anchor] + np.asarray(off)
        t += sign * np.exp(-np.linalg.norm(master.pos - p, axis=1)
                           / spec["length_mm"])
    return t / np.abs(t[master.gsn_idx]).max()


# ---------------------------------------------------------------------------
class Body:
    def __init__(self, master, bp, grid):
        self.master, self.bp, self.grid = master, bp, grid
        self.names = list(TEMPLATES)
        self.topos = {n: topography(master, n) for n in self.names}

    def T(self, arr, names):
        """(d, k) topographies in the array's working coordinates."""
        if not names:
            return np.zeros((arr.d, 0))
        return np.column_stack([arr.project(self.topos[n]) for n in names])

    def noise_psd(self, name):
        """Per-sample PSD (µV^2 at the peak electrode) of body noise."""
        kind = TEMPLATES[name]["spectrum"]
        rms = self.bp.noise_rms_uV.get(name, 0.0)
        G = (self.bp.noise_scale * rms ** 2 * spectrum_shape(kind, self.grid.f)
             / _norm_constant(kind))
        return self.grid.density_to_psd(G)

    def noise_components(self, arr):
        out = []
        for n in self.names:
            if self.bp.noise_rms_uV.get(n, 0.0) > 0 and self.bp.noise_scale:
                t = self.T(arr, [n])
                out.append(Component(f"body:{n}", t @ t.T, self.noise_psd(n),
                                     "body"))
        return out

    def signal_terms(self, code, arr, contrasts=True):
        """[(G (d, K), spectrum (F,))] of the code-related body signal
        (µV). contrasts=False: per-alternative means."""
        if not code.body:
            return []
        S = np.fft.rfft(code.pop_profile(self.grid))
        S = S / max(np.abs(code.pop_profile(self.grid)).max(), 1e-12)
        G = 0.0
        for n, b in code.body.items():
            if contrasts:
                b = b[1:] - b[0] if code.kind == "discrete" else b
            G = G + np.outer(arr.project(self.topos[n]), b)
        return [(G, S)]

    def cleaning_basis(self, arr, names=None):
        """(d, d - k) orthonormal basis of the data kept after projecting
        out the topographies `names` (default: BodyParams.cleaning)."""
        names = self.bp.cleaning if names is None else names
        T = self.T(arr, list(names))
        if T.shape[1] == 0:
            return np.eye(arr.d)
        U, s, _ = np.linalg.svd(T, full_matrices=True)
        k = int((s > s.max() * 1e-10).sum())
        return U[:, k:]
