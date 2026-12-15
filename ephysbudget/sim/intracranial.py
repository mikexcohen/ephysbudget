"""Intracranial branches (ECoG, LFP): contacts, near-field forward model,
brain noise at the contacts.   [H1: α_proj, α_chan; H2: α_noise]

Physics
-------
Each cortical vertex is a column of the kernel populations: the laminar
transmembrane current profile of one spike (``TransferKernels.current_tf``,
nA per depth bin, monopole-free) is placed along the outward normal with the
mean soma ``soma_depth_mm`` below the pia (pia = white surface + thickness x
normal). Intracranial contacts see the full profile (all multipoles), not
only its dipole: this is the near field that the EEG branch collapses to a
dipole.

Volume conductor: homogeneous tissue (``conductivity``), potential of a
point current I at distance r: I / (4πσr) (µV for nA, mm, S/m). An ECoG grid's
insulating backing is an insulating plane at the contacts: by the method of
images the potential on it is doubled. Skull and scalp are not modelled for
intracranial contacts (they are farther than the sources that dominate).

Lateral structure: one spike's postsynaptic currents are spread over the
kernel population's disc (radius ``kernels.radius_um``). A vertex's neurons
are spread over its mesh support (hat function on the source-space mesh,
normalized to the vertex's cortical area). Close to contacts this support is
integrated numerically on the flat mesh triangles within ``near_radius_mm``
(spacing adapted to the distance, ``quad_min_mm`` to ``quad_max_mm``);
beyond, a 7-point disc rule per vertex is used (point sources beyond 15 mm).

Neurons are independent, so intrinsic shot noise at the contacts is an
integral over the sheet of products of single-spike potentials. Near
contacts this resolves neurons below the vertex scale, which dominates LFP
shot noise. The per-vertex counts of the dip/bg observers remain sufficient
statistics (each neuron belongs to one vertex, whose code weight and
background it carries), so the data-processing inequality still holds.

Depth modes. The current profiles of all populations and frequencies span a
few depth modes u_r (SVD, singular values above ``mode_tol``). A contact's
lead for vertex v is K_r[e, v] (µV per nA of mode-r current), and population
X delivers Q_Xr(f) nA of mode r per spike. Different modes are not in
phase, so the noise has complex cross-spectra between modes:
  shot:       Σ_rs C^shot_rs ψ_rs(f),  ψ_rs = Σ_X drive_X Q_Xr conj(Q_Xs)
  background: Σ_rs (K_r A C_s A K_s^T) psd_q(f) p_r conj(p_s),
              p_r = Σ_X drive_X Q_Xr
(noise.SpectralNoise supports complex components.)

Arrays. Contacts are grouped into named arrays (ECoG grids, Utah arrays,
laminar probes). Potentials are referenced to a distant ideal reference
(potential 0) with its own instrument noise, which is common to all
channels. The dense virtual array (α_proj) is the actual contacts plus
dense points (ECoG: on the draped sheet; LFP: a lattice around each probe),
so it is a superset and α_chan <= 1 holds exactly.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from ..params import repo_path

import numpy as np
from scipy.spatial import cKDTree

from .arrays import Array
from .noise import Component, corr_matrix, instrument_density

FAR_DISC_MM = 15.0         # vertices beyond: point sources (SIM)
TABLE_RHO_MM = 10.0        # extent of the mode-potential tables (SIM)
TABLE_H_MM = 10.0


# ---------------------------------------------------------------------------
# uniform-disc potential
_DISC = None


def _disc_F(u, t, n_theta=2048, n_gl=256):
    """F(u, t) = (1/π) ∫_{|s|<1} d²s / sqrt(|u - s|² + t²): potential (x a)
    of a unit current spread uniformly over a disc of radius a, at lateral
    distance u·a and height t·a. Polar integration around the field point's
    projection; the radial integral is analytic."""
    u = np.atleast_1d(np.asarray(u, float))[:, None, None]
    t = np.atleast_1d(np.asarray(t, float))[None, :, None]
    th = (np.arange(n_theta) + 0.5) * 2 * np.pi / n_theta
    s, c = np.sin(th), np.cos(th)
    R2 = -u * c + np.sqrt(np.clip(1 - u ** 2 * s ** 2, 0, None))
    inside = 2 * (np.sqrt(R2 ** 2 + t ** 2) - t).mean(-1)
    # outside the disc: θ = π + α sin φ (removes the edge singularity)
    x, w = np.polynomial.legendre.leggauss(n_gl)
    phi = x * np.pi / 2
    w = w * np.pi / 2
    alpha = np.arcsin(np.clip(1 / np.maximum(u, 1), 0, 1))
    th2 = np.pi + alpha * np.sin(phi)
    s2, c2 = np.sin(th2), np.cos(th2)
    root = np.sqrt(np.clip(1 - u ** 2 * s2 ** 2, 0, None))
    R1o, R2o = -u * c2 - root, -u * c2 + root
    integ = (np.sqrt(R2o ** 2 + t ** 2) - np.sqrt(R1o ** 2 + t ** 2)) \
        * alpha * np.cos(phi)
    outside = (integ * w).sum(-1) / np.pi
    return np.where(u[..., 0] <= 1, inside, outside)


def _disc_table():
    global _DISC
    if _DISC is None:
        g = np.r_[np.linspace(0, 2, 161), np.linspace(2.025, 12, 400)]
        _DISC = (g, g, _disc_F(g, g))
    return _DISC


def disc_potential(rho, h, a):
    """Potential per unit current (1/mm) at lateral distance rho and height
    h (mm) from a uniform disc source of radius a (mm); a = 0: point."""
    rho, h = np.abs(np.asarray(rho, float)), np.abs(np.asarray(h, float))
    r = np.sqrt(rho ** 2 + h ** 2)
    if np.all(np.asarray(a) == 0):
        return 1 / np.maximum(r, 1e-9)
    a = np.broadcast_to(np.asarray(a, float), r.shape)
    out = 1 / np.maximum(r, 1e-9)
    sel = (a > 0) & (rho < 12 * a) & (h < 12 * a)
    if sel.any():
        gu, gt, F = _disc_table()
        out[sel] = _bilinear(gu, gt, F[None], rho[sel] / a[sel],
                             h[sel] / a[sel])[0] / a[sel]
    return out


def _bilinear(gx, gy, T, x, y):
    """Bilinear interpolation of tables T (n, len(gx), len(gy)) at points
    (x, y); values clipped to the grid."""
    x = np.clip(x, gx[0], gx[-1])
    y = np.clip(y, gy[0], gy[-1])
    i = np.clip(np.searchsorted(gx, x) - 1, 0, len(gx) - 2)
    j = np.clip(np.searchsorted(gy, y) - 1, 0, len(gy) - 2)
    fx = (x - gx[i]) / (gx[i + 1] - gx[i])
    fy = (y - gy[j]) / (gy[j + 1] - gy[j])
    return ((1 - fx) * (1 - fy) * T[:, i, j] + fx * (1 - fy) * T[:, i + 1, j]
            + (1 - fx) * fy * T[:, i, j + 1] + fx * fy * T[:, i + 1, j + 1])


# ---------------------------------------------------------------------------
# geometry
def cortical_thickness(anat, cache_dir="cache"):
    """(n,) cortical thickness (mm) per source: |pial - white| of the same
    FreeSurfer vertex (fsaverage); 2.5 mm on the synthetic sphere head."""
    t = getattr(anat, "_thickness", None)
    if t is not None:
        return t
    if anat.meta.get("source") == "fsaverage":
        import mne
        from .anatomy import fetch_fsaverage
        fs_dir = fetch_fsaverage(cache_dir)
        t = []
        for h, hs in enumerate(("lh", "rh")):
            vn = np.asarray(anat.meta["vertno"][h], int)
            w, _ = mne.read_surface(fs_dir / "surf" / f"{hs}.white",
                                    verbose=False)
            p, _ = mne.read_surface(fs_dir / "surf" / f"{hs}.pial",
                                    verbose=False)
            t.append(np.linalg.norm(p[vn] - w[vn], axis=1))
        t = np.concatenate(t)
    else:
        t = np.full(anat.n, 2.5)
    anat._thickness = t
    return t


def pia(anat, cache_dir="cache"):
    """(n, 3) pial point above each source (white surface + thickness)."""
    return anat.pos + cortical_thickness(anat, cache_dir)[:, None] * anat.nn


def _frame(n):
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1), n


def envelope_normal(anat, center, radius_mm=15.0, cache_dir="cache"):
    """Outward normal of the cortical envelope around a source: the
    area-weighted mean normal within radius_mm (sulcal walls cancel)."""
    P = pia(anat, cache_dir)
    sel = (np.linalg.norm(P - P[center], axis=1) <= radius_mm) & \
        (anat.hemi == anat.hemi[center])
    n = (anat.area[sel, None] * anat.nn[sel]).sum(0)
    return n / np.linalg.norm(n)


def exposure_depth(anat, cache_dir="cache"):
    """(n,) depth (mm) of each source's pial point below the convex hull of
    its hemisphere's pial points: ~0 on exposed crowns, large in sulci and
    the insula. Where an ECoG grid or a Utah array can reach."""
    from scipy.spatial import ConvexHull
    P = pia(anat, cache_dir)
    out = np.zeros(anat.n)
    for h in np.unique(anat.hemi):
        sel = anat.hemi == h
        eq = ConvexHull(P[sel]).equations
        out[sel] = -(P[sel] @ eq[:, :3].T + eq[:, 3]).max(1)
    return out


def exposed_vertices(anat, max_depth_mm=2.0, roi=True, cache_dir="cache"):
    """Sources whose pia is within max_depth_mm of the hemisphere's
    envelope (reachable by grids and Utah arrays); ROI only by default."""
    depth = exposure_depth(anat, cache_dir)
    pool = anat.roi_idx if roi else np.arange(anat.n)
    return pool[depth[pool] < max_depth_mm]


def exposed_pairs(anat, separation_mm, n=1, seed=0, max_depth_mm=2.0,
                  tol_mm=1.5, cache_dir="cache"):
    """Up to n pairs of patch centres, both on exposed ROI cortex, at
    geodesic distance separation_mm ± tol_mm. First centres in random order
    (seed); each takes its first candidate partner (deterministic)."""
    exposed = exposed_vertices(anat, max_depth_mm, True, cache_dir)
    out = []
    for c in np.random.default_rng(seed).permutation(exposed):
        dg = anat.geodesic_from(c, limit=separation_mm + 5)
        cand = exposed[np.abs(dg[exposed] - separation_mm) < tol_mm]
        if len(cand):
            out.append((int(c), int(cand[0])))
            if len(out) == n:
                break
    return out


def nearest_exposed(anat, point, max_depth_mm=2.0, roi=True,
                    cache_dir="cache"):
    """Exposed source nearest (Euclidean) to a point (mm), e.g. where to
    centre a grid between two patches or to insert a Utah array above a
    sulcal source."""
    exposed = exposed_vertices(anat, max_depth_mm, roi, cache_dir)
    return int(exposed[np.argmin(np.linalg.norm(anat.pos[exposed]
                                                - np.asarray(point),
                                                axis=1))])


def nearest_crown(anat, point, label=None, max_depth_mm=1.0,
                  max_tilt_deg=20.0, cache_dir="cache"):
    """Gyral crown nearest (Euclidean) to a point, e.g. where to insert a
    Utah array next to a sulcal source: within max_depth_mm of the
    envelope, and locally flat (the envelope normal within 3 mm tilted by
    less than max_tilt_deg from the one within 15 mm), so an array there
    goes in perpendicular to the cortex rather than over a sulcal lip.
    ``label``: restrict to one anatomical label index (e.g. the gyrus the
    source belongs to)."""
    depth = exposure_depth(anat, cache_dir)
    cand = np.where(depth < max_depth_mm)[0]
    if label is not None:
        cand = cand[anat.labels[cand] == label]
    cand = cand[np.argsort(np.linalg.norm(anat.pos[cand] - np.asarray(point),
                                          axis=1))]
    cos_max = np.cos(np.radians(max_tilt_deg))
    for c in cand:
        if (envelope_normal(anat, c, 3.0, cache_dir)
                @ envelope_normal(anat, c, 15.0, cache_dir)) > cos_max:
            return int(c)
    raise ValueError("no crown vertex found")


# ---------------------------------------------------------------------------
@dataclass
class Contacts:
    """Contact positions (mm, anatomy frame), normals, radii (0 = point)
    and labels; ``groups`` maps array names to contact indices."""
    pos: np.ndarray
    normal: np.ndarray
    radius: np.ndarray
    labels: list
    groups: dict = field(default_factory=dict)
    frames: dict = field(default_factory=dict)    # array -> layout info

    def __post_init__(self):
        self.pos = np.asarray(self.pos, float).reshape(-1, 3)
        self.normal = np.asarray(self.normal, float).reshape(-1, 3)
        self.radius = np.broadcast_to(np.asarray(self.radius, float),
                                      (len(self.pos),)).copy()

    @property
    def n(self):
        return len(self.pos)

    @staticmethod
    def concat(parts):
        parts = [p for p in parts if p is not None and p.n]
        off, groups, frames = 0, {}, {}
        for p in parts:
            for k, v in p.groups.items():
                groups[k] = np.asarray(v, int) + off
            frames.update(p.frames)
            off += p.n
        return Contacts(np.vstack([p.pos for p in parts]),
                        np.vstack([p.normal for p in parts]),
                        np.concatenate([p.radius for p in parts]),
                        sum([list(p.labels) for p in parts], []), groups,
                        frames)

    def key(self):
        h = hashlib.md5(np.ascontiguousarray(self.pos).tobytes()
                        + np.ascontiguousarray(self.normal).tobytes()
                        + self.radius.tobytes())
        return h.hexdigest()[:10]


def _drape(P, c, e1, e2, n0, offsets, gap, r_drape):
    """Sheet points resting on the cortex: each lattice offset (x, y) drops
    along -n0 onto the highest pial point within r_drape laterally."""
    d = P - c
    px, py, ph = d @ e1, d @ e2, d @ n0
    tree = cKDTree(np.c_[px, py])
    out = np.zeros((len(offsets), 3))
    for i, (x, y) in enumerate(offsets):
        near = tree.query_ball_point([x, y], r_drape)
        if not near:
            near = [tree.query([x, y])[1]]
        out[i] = c + x * e1 + y * e2 + (ph[near].max() + gap) * n0
    return out


def _lattice_normals(pos, shape, n0):
    """Per-point normals of a draped lattice (rows x cols, row-major)."""
    Pg = pos.reshape(shape + (3,))
    t1 = np.gradient(Pg, axis=0) if shape[0] > 1 else np.zeros_like(Pg)
    t2 = np.gradient(Pg, axis=1) if shape[1] > 1 else np.zeros_like(Pg)
    n = np.cross(t1, t2).reshape(-1, 3)
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(norm > 1e-9, n / np.maximum(norm, 1e-12), n0)
    return n * np.sign(n @ n0)[:, None]


def _hemi_pia(anat, center, cache_dir):
    P = pia(anat, cache_dir)
    return P[anat.hemi == anat.hemi[center]], P[center]


def ecog_grid(anat, center, ip, name="ecog", shape=None, pitch_mm=None,
              diam_mm=None, cache_dir="cache"):
    """Subdural grid centered over source ``center``, draped on the cortex
    (contacts rest on the crowns and bridge sulci narrower than about
    2 x ip.ecog_bridge_mm)."""
    shape = tuple(shape or ip.ecog_shape)
    pitch = ip.ecog_pitch_mm if pitch_mm is None else pitch_mm
    diam = ip.ecog_diam_mm if diam_mm is None else diam_mm
    n0 = envelope_normal(anat, center, cache_dir=cache_dir)
    e1, e2, n0 = _frame(n0)
    P, c = _hemi_pia(anat, center, cache_dir)
    ii, jj = np.meshgrid((np.arange(shape[0]) - (shape[0] - 1) / 2) * pitch,
                         (np.arange(shape[1]) - (shape[1] - 1) / 2) * pitch,
                         indexing="ij")
    off = np.c_[ii.ravel(), jj.ravel()]
    r_drape = max(ip.ecog_bridge_mm, diam / 2 + 0.5)
    pos = _drape(P, c, e1, e2, n0, off, ip.ecog_gap_mm, r_drape)
    nrm = _lattice_normals(pos, shape, n0)
    labels = [f"{name}-{i}-{j}" for i in range(shape[0])
              for j in range(shape[1])]
    frame = dict(kind="ecog", c=c.tolist(), e=[e1.tolist(), e2.tolist(),
                                               n0.tolist()],
                 extent=[float(off[:, 0].min()), float(off[:, 0].max()),
                         float(off[:, 1].min()), float(off[:, 1].max())],
                 center=int(center))
    return Contacts(pos, nrm, diam / 2, labels, {name: np.arange(len(pos))},
                    {name: frame})


def utah_array(anat, center, ip, name="utah", cache_dir="cache"):
    """Utah array (side x side, corners dropped) inserted at source
    ``center``: tips ``utah_depth_mm`` below the local pia."""
    k, pitch = ip.utah_side, ip.utah_pitch_mm
    n0 = envelope_normal(anat, center, radius_mm=3.0, cache_dir=cache_dir)
    e1, e2, n0 = _frame(n0)
    _, c = _hemi_pia(anat, center, cache_dir)
    g = (np.arange(k) - (k - 1) / 2) * pitch
    ii, jj = np.meshgrid(g, g, indexing="ij")
    keep = np.ones((k, k), bool)
    if k > 2:
        keep[[0, 0, -1, -1], [0, -1, 0, -1]] = False
    off = np.c_[ii[keep], jj[keep]]
    pos = c + off[:, :1] * e1 + off[:, 1:] * e2 - ip.utah_depth_mm * n0
    labels = [f"{name}-{i}" for i in range(len(pos))]
    frame = dict(kind="utah", c=c.tolist(), e=[e1.tolist(), e2.tolist(),
                                               n0.tolist()],
                 extent=[float(g[0]), float(g[-1]), float(g[0]),
                         float(g[-1])],
                 depths=[ip.utah_depth_mm], center=int(center))
    return Contacts(pos, np.tile(n0, (len(pos), 1)), 0.0, labels,
                    {name: np.arange(len(pos))}, {name: frame})


def laminar_probe(anat, center, ip, name="laminar", cache_dir="cache"):
    """Laminar probe along the local normal at source ``center``."""
    n0 = envelope_normal(anat, center, radius_mm=3.0, cache_dir=cache_dir)
    e1, e2, n0 = _frame(n0)
    _, c = _hemi_pia(anat, center, cache_dir)
    depths = (np.arange(ip.laminar_n) + 0.5) * ip.laminar_spacing_mm
    pos = c - depths[:, None] * n0
    labels = [f"{name}-{i}" for i in range(len(pos))]
    frame = dict(kind="laminar", c=c.tolist(), e=[e1.tolist(), e2.tolist(),
                                                  n0.tolist()],
                 extent=[0.0, 0.0, 0.0, 0.0], depths=depths.tolist(),
                 center=int(center))
    return Contacts(pos, np.tile(n0, (len(pos), 1)), 0.0, labels,
                    {name: np.arange(len(pos))}, {name: frame})


def dense_points(anat, contacts: Contacts, ip, cache_dir="cache"):
    """Dense virtual points around every array of ``contacts`` (without the
    contacts themselves): ECoG, a draped sheet lattice; LFP, a lattice
    around each probe at the probe's depths +- dense_lfp_depths_mm."""
    parts = []
    for name, fr in contacts.frames.items():
        c = np.array(fr["c"])
        e1, e2, n0 = (np.array(v) for v in fr["e"])
        x0, x1, y0, y1 = fr["extent"]
        if fr["kind"] == "ecog":
            m, p = ip.dense_ecog_margin_mm, ip.dense_ecog_pitch_mm
            xs = np.arange(x0 - m, x1 + m + 1e-9, p)
            ys = np.arange(y0 - m, y1 + m + 1e-9, p)
            ii, jj = np.meshgrid(xs, ys, indexing="ij")
            off = np.c_[ii.ravel(), jj.ravel()]
            P, _ = _hemi_pia(anat, fr["center"], cache_dir)
            pos = _drape(P, c, e1, e2, n0, off, ip.ecog_gap_mm,
                         ip.ecog_bridge_mm)
            nrm = _lattice_normals(pos, ii.shape, n0)
        else:
            m, p = ip.dense_lfp_margin_mm, ip.dense_lfp_pitch_mm
            xs = np.arange(x0 - m, x1 + m + 1e-9, p)
            ys = np.arange(y0 - m, y1 + m + 1e-9, p)
            ii, jj = np.meshgrid(xs, ys, indexing="ij")
            dep = np.unique(np.round(np.add.outer(
                fr["depths"], ip.dense_lfp_depths_mm).ravel(), 6))
            dep = dep[dep > 0]
            off = np.c_[ii.ravel(), jj.ravel()]
            pos = (c + off[:, None, :1] * e1 + off[:, None, 1:] * e2
                   - dep[None, :, None] * n0).reshape(-1, 3)
            nrm = np.tile(n0, (len(pos), 1))
        parts.append(Contacts(pos, nrm, 0.0,
                              [f"{name}-dense{i}" for i in range(len(pos))]))
    return Contacts.concat(parts) if parts else None


# ---------------------------------------------------------------------------
class DepthModes:
    """Laminar current profiles in a few depth modes (see module doc).

    u (R, n_z) orthonormal depth modes; Q (n_pop, R, F) nA of mode r per
    spike; z_mm (n_z,) bin centers relative to the mean soma; drive
    (n_pop,) spikes per bin per mm^2 at baseline."""

    def __init__(self, kernels, grid, tol=1e-4):
        I = kernels.current_tf(grid.fs, grid.n_t)       # (P, Z, F) nA
        pops = kernels.populations
        self.drive = np.array([kernels.density[X] * kernels.rate[X]
                               for X in pops]) * grid.dt
        wts = np.sqrt(self.drive[:, None] * grid.weights[None, :])
        A = np.moveaxis(I * wts[:, None, :], 1, 0).reshape(I.shape[1], -1)
        U, s, _ = np.linalg.svd(np.c_[A.real, A.imag], full_matrices=False)
        R = int((s > tol * s[0]).sum())
        self.u = U[:, :R].T                              # (R, Z)
        self.sv = s
        self.Q = np.einsum("rz,pzf->prf", self.u, I)     # (P, R, F)
        self.z_mm = kernels.z_centers_um * 1e-3
        self.a_mm = kernels.radius_um * 1e-3
        self.captured = float((s[:R] ** 2).sum() / (s ** 2).sum())

    @property
    def R(self):
        return self.u.shape[0]

    def psi_shot(self):
        """(R, R, F) Σ_X drive_X Q_Xr conj(Q_Xs)."""
        return np.einsum("p,prf,psf->rsf", self.drive, self.Q,
                         np.conj(self.Q))

    def p_bg(self):
        """(R, F) Σ_X drive_X Q_Xr."""
        return np.einsum("p,prf->rf", self.drive, self.Q)

    def spectra(self, g, U):
        """(R, F) mode spectra of a source term (g per population, U)."""
        return np.einsum("p,prf->rf", g, self.Q) * U[None, :]


class _ModeTable:
    """Ψ_r(ρ, H): potential (µV per nA, before the image factor) at a
    point at lateral distance ρ from a column's axis and height H above its
    mean soma, per unit mode-r current, one spike's currents spread over the
    population disc."""

    def __init__(self, modes: DepthModes, sigma):
        rho = np.r_[0.0, np.geomspace(0.004, TABLE_RHO_MM, 260)]
        H = np.r_[np.arange(-1.0, 2.0, 0.01),
                  np.geomspace(2.0, TABLE_H_MM, 80)]
        H = np.unique(np.r_[-np.geomspace(1.0, TABLE_H_MM, 80), H])
        RR, HH = np.meshgrid(rho, H, indexing="ij")
        T = 0.0
        for j, z in enumerate(modes.z_mm):
            D = disc_potential(RR, HH - z, modes.a_mm)
            T = T + modes.u[:, j, None, None] * D[None]
        self.rho, self.H = rho, H
        self.T = T / (4 * np.pi * sigma)
        self.modes, self.sigma = modes, sigma

    def __call__(self, rho, H):
        """(R, n) for points (rho, H); exact point sums outside the table."""
        out = _bilinear(self.rho, self.H, self.T, rho, H)
        far = (rho > self.rho[-1]) | (H < self.H[0]) | (H > self.H[-1])
        if far.any():
            r = np.sqrt(rho[far, None] ** 2
                        + (H[far, None] - self.modes.z_mm[None]) ** 2)
            out[:, far] = (self.modes.u @ (1 / r).T) / (4 * np.pi
                                                        * self.sigma)
        return out


# ---------------------------------------------------------------------------
_CACHE_VERSION = 2


class NearField:
    """Leads and brain-noise geometry of a contact set (whole cortex).

    K (R, n_e, n_v): µV per nA of mode-r current per vertex (vertex-average
    over its support, image factor included).
    C_shot (R n_e, R n_e): Σ_v ∫ (single-spike potential products) per unit
    spike density, mode-major blocks; C_bg (R n_e, R n_e): K A C_s A K^T per
    unit q. Cached on disk."""

    def __init__(self, anat, modes: DepthModes, contacts: Contacts, ip,
                 image, bp, cache_dir="cache", verbose=False, ref_pos=None):
        self.anat, self.modes, self.contacts, self.ip = anat, modes, contacts, ip
        # quadrature resolution follows the distance to these contacts only
        # ((positions, radii) of the actual contacts), so a dense superset
        # reproduces the actual contacts' leads and noise exactly
        self.ref_pos = contacts.pos if ref_pos is None else ref_pos[0]
        self.ref_radius = (contacts.radius if ref_pos is None
                           else ref_pos[1])
        self.image = float(image)
        self.bp = bp
        self.cache_dir = repo_path(cache_dir)
        self.verbose = verbose
        key = self._key()
        fname = self.cache_dir / f"nearfield_{key}.npz"
        if fname.exists():
            d = np.load(fname)
            self.K = d["K"]
            self.C_shot, self.C_bg = d["C_shot"], d["C_bg"]
        else:
            self._compute()
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez(fname, K=self.K, C_shot=self.C_shot, C_bg=self.C_bg)

    def _key(self):
        ip = self.ip
        d = dict(v=_CACHE_VERSION, anat=self.anat.key(),
                 contacts=self.contacts.key(), image=self.image,
                 u=hashlib.md5(np.round(self.modes.u, 10).tobytes())
                 .hexdigest(), z=self.modes.z_mm.tolist(),
                 a=self.modes.a_mm, soma=ip.soma_depth_mm,
                 sigma=ip.conductivity, near=ip.near_radius_mm,
                 qmin=ip.quad_min_mm, qmax=ip.quad_max_mm,
                 L=self.bp.length_mm, inter=self.bp.interhemispheric,
                 ref=hashlib.md5(np.ascontiguousarray(self.ref_pos)
                                 .tobytes() + self.ref_radius.tobytes()
                                 ).hexdigest(),
                 thick=hashlib.md5(cortical_thickness(
                     self.anat, self.cache_dir).tobytes()).hexdigest())
        return hashlib.md5(json.dumps(d, sort_keys=True).encode()
                           ).hexdigest()[:12]

    # ------------------------------------------------------------ geometry
    def soma(self):
        """(n_v, 3) mean soma position of each vertex's column."""
        a = self.anat
        t = cortical_thickness(a, self.cache_dir)
        return a.pos + (t - self.ip.soma_depth_mm)[:, None] * a.nn

    # ------------------------------------------------------------ compute
    def _compute(self):
        a, m, C = self.anat, self.modes, self.contacts
        R, ne, nv = m.R, C.n, a.n
        self.table = _ModeTable(m, self.ip.conductivity)
        self.K = self._far_leads()
        Kn, corr = self._near()
        for v, (idx, Kv) in Kn.items():
            self.K[:, idx, v] = Kv
        self.K *= self.image
        # shot: Σ_v area K_r K_s^T + near corrections (already x image^2)
        Ka = (self.K * a.area[None, None, :]).reshape(R * ne, nv)
        Kf = self.K.reshape(R * ne, nv)
        self.C_shot = Ka @ Kf.T
        for idx, M in corr:
            ii = (np.arange(R)[:, None] * ne + idx[None, :]).ravel()
            self.C_shot[np.ix_(ii, ii)] += M * self.image ** 2
        self.C_shot = 0.5 * (self.C_shot + self.C_shot.T)
        self.C_bg = self._bg_cov(Ka)
        self.K = self.K.astype(np.float32) if ne > 600 else self.K

    def _far_leads(self):
        """Leads from per-depth point sources at each vertex; a 7-point disc
        rule over the vertex's area for contact-vertex pairs closer than
        FAR_DISC_MM."""
        a, m, C = self.anat, self.modes, self.contacts
        sig = self.ip.conductivity
        soma = self.soma()
        K = np.zeros((m.R, C.n, a.n))
        chunk = max(8, int(1e7 / (C.n * len(m.z_mm))))
        th = np.arange(6) * np.pi / 3
        for v0 in range(0, a.n, chunk):
            vs = np.arange(v0, min(v0 + chunk, a.n))
            col = soma[vs, None, :] + m.z_mm[None, :, None] * a.nn[vs, None]
            d = np.linalg.norm(C.pos[:, None, None, :] - col[None], axis=-1)
            phi = 1 / np.maximum(d, 1e-6)                # (ne, nvs, Z)
            dpair = d.min(-1)                            # (ne, nvs)
            close = np.flatnonzero((dpair < FAR_DISC_MM).any(0))
            if len(close):
                vc = vs[close]
                Rv = np.sqrt(a.area[vc] / np.pi) * np.sqrt(2 / 3)
                e1 = np.cross(a.nn[vc], [1.0, 0, 0])
                bad = np.linalg.norm(e1, axis=1) < 0.1
                e1[bad] = np.cross(a.nn[vc][bad], [0, 1.0, 0])
                e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
                e2 = np.cross(a.nn[vc], e1)
                acc = 0.25 * phi[:, close]
                for t in th:
                    off = Rv[:, None] * (np.cos(t) * e1 + np.sin(t) * e2)
                    dd = np.linalg.norm(C.pos[:, None, None, :]
                                        - (col[close] + off[:, None, :])[None],
                                        axis=-1)
                    acc = acc + 0.125 / np.maximum(dd, 1e-6)
                use = (dpair[:, close] < FAR_DISC_MM)[..., None]
                phi[:, close] = np.where(use, acc, phi[:, close])
            K[:, :, vs] = np.einsum("rz,evz->rev", m.u, phi)
        return K / (4 * np.pi * sig)

    def _near(self):
        """Near-zone leads and shot-noise corrections by quadrature over
        the mesh support of every vertex within near_radius of a contact.

        Returns ({v: (contact idx, K (R, n_idx))}, [(idx, M (R n_idx)^2)])
        with M = c_v Σ_q a_q λ_qv Φ Φ^T - area_v K K^T (before image)."""
        a, m, C, ip = self.anat, self.modes, self.contacts, self.ip
        t = cortical_thickness(a, self.cache_dir)
        tree = cKDTree(a.pos)
        near_lists = tree.query_ball_point(C.pos, ip.near_radius_mm)
        by_v = {}
        for e, vs in enumerate(near_lists):
            for v in vs:
                by_v.setdefault(v, []).append(e)
        tris = a.tris
        inc = [[] for _ in range(a.n)]
        for ti, tr in enumerate(tris):
            for v in tr:
                inc[v].append(ti)
        Kn, corr = {}, []
        R = m.R
        for count, (v, es) in enumerate(sorted(by_v.items())):
            idx = np.array(sorted(es))
            num = np.zeros((R, len(idx)))
            den = 0.0
            M = np.zeros((R * len(idx), R * len(idx)))
            for ti in inc[v]:
                tr = tris[ti]
                lam, w_area = self._tri_points(tr)
                lv = lam[:, list(tr).index(v)]
                wq = w_area * lv
                keep = wq > 0
                lam, wq = lam[keep], wq[keep]
                X = lam @ a.pos[tr]
                nq = lam @ a.nn[tr]
                nq /= np.linalg.norm(nq, axis=1, keepdims=True)
                sq = X + ((lam @ t[tr]) - ip.soma_depth_mm)[:, None] * nq
                for q0 in range(0, len(wq), 2000):
                    sl = slice(q0, q0 + 2000)
                    Phi = self._phi(idx, sq[sl], nq[sl])   # (R, n_idx, nq)
                    num += Phi @ wq[sl]
                    Pf = Phi.reshape(R * len(idx), -1)
                    M += (Pf * wq[sl]) @ Pf.T
                den += wq.sum()
            Kv = num / den
            cv = a.area[v] / den
            Kf = Kv.reshape(-1)
            corr.append((idx, cv * M - a.area[v] * np.outer(Kf, Kf)))
            Kn[v] = (idx, Kv)
            if self.verbose and count % 50 == 0:
                print(f"  near field: vertex {count + 1}/{len(by_v)}")
        return Kn, corr

    def _tri_points(self, tr):
        """Barycentric centroids of a uniform subdivision of triangle tr
        and their areas. Spacing: a third of the distance from the nearest
        actual contact to the triangle's cortical column (white surface to
        pia), plus that contact's radius, within [quad_min_mm,
        quad_max_mm]."""
        a = self.anat
        P = a.pos[tr]
        edge = max(np.linalg.norm(P[0] - P[1]), np.linalg.norm(P[1] - P[2]),
                   np.linalg.norm(P[2] - P[0]))
        cen = P.mean(0)
        rad = np.linalg.norm(P - cen, axis=1).max()
        nt = np.cross(P[1] - P[0], P[2] - P[0])
        area = 0.5 * np.linalg.norm(nt)
        nt /= np.linalg.norm(nt)
        nt *= np.sign(nt @ a.nn[tr].sum(0))
        tmax = cortical_thickness(a, self.cache_dir)[tr].max()
        d = self.ref_pos - cen
        h = d @ nt
        lat = np.maximum(np.linalg.norm(d - h[:, None] * nt, axis=1) - rad,
                         0.0)
        vert = np.maximum(np.maximum(h - tmax, -h), 0.0)
        dist = np.sqrt(lat ** 2 + vert ** 2) + self.ref_radius
        s = np.clip(dist.min() / 3, self.ip.quad_min_mm, self.ip.quad_max_mm)
        n = int(min(np.ceil(edge / s), 120))
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        up = (i + j) <= n - 1
        dn = (i + j) <= n - 2
        b = np.r_[np.c_[i[up] + 1 / 3, j[up] + 1 / 3],
                  np.c_[i[dn] + 2 / 3, j[dn] + 2 / 3]] / n
        lam = np.c_[1 - b.sum(1), b]
        return lam, np.full(len(lam), area / n ** 2)

    def _phi(self, idx, soma_q, nq):
        """(R, n_idx, n_q) potentials (µV/nA, no image) of single-spike mode
        currents at quadrature columns; contact discs by a 7-point rule."""
        C = self.contacts
        pos, rad = C.pos[idx], C.radius[idx]
        if np.any(rad > 0):
            e1 = np.array([_frame(n)[0] for n in C.normal[idx]])
            e2 = np.cross(C.normal[idx] / np.linalg.norm(
                C.normal[idx], axis=1, keepdims=True), e1)
            r = (rad * np.sqrt(2 / 3))[:, None]
            offs = [(0.25, np.zeros_like(pos))] + [
                (0.125, r * (np.cos(t) * e1 + np.sin(t) * e2))
                for t in np.arange(6) * np.pi / 3]
        else:
            offs = [(1.0, np.zeros_like(pos))]
        out = 0.0
        for w, off in offs:
            d = (pos + off)[:, None, :] - soma_q[None]       # (n_idx, nq, 3)
            H = (d * nq[None]).sum(-1)
            rho = np.linalg.norm(d - H[..., None] * nq[None], axis=-1)
            out = out + w * self.table(rho.ravel(), H.ravel()).reshape(
                self.modes.R, len(idx), len(soma_q))
        return out

    def _bg_cov(self, Ka, block=2000):
        """K A C_s A K^T for the background correlation exp(-d/L)."""
        a = self.anat
        Y = np.zeros_like(Ka)
        for b0 in range(0, a.n, block):
            b = slice(b0, min(b0 + block, a.n))
            Cs = corr_matrix(a.pos[b], a.pos, a.hemi[b], a.hemi,
                             self.bp.length_mm, self.bp.interhemispheric)
            Y[:, b] = Ka @ Cs.T
        C = Y @ Ka.T
        return 0.5 * (C + C.T)


# ---------------------------------------------------------------------------
class Intracranial:
    """ECoG or LFP branch: named arrays of contacts, near-field forward
    model, brain-noise components at the contacts.

    Arrays use a distant ideal reference: working coordinates are the
    contact potentials themselves (basis = identity)."""
    has_body = False

    def __init__(self, modality, anat, kernels, grid, arrays, ip, bp,
                 cache_dir="cache", verbose=False):
        if modality not in ("ecog", "lfp"):
            raise ValueError(modality)
        self.modality = modality
        self.anat, self.kernels, self.grid = anat, kernels, grid
        self.ip, self.bp = ip, bp
        self.cache_dir = cache_dir
        self.verbose = verbose
        self.image = 2.0 if (modality == "ecog" and ip.ecog_backing) else 1.0
        self.modes = DepthModes(kernels, grid, ip.mode_tol)
        self.contacts = Contacts.concat(list(arrays))
        self.names = list(self.contacts.groups)
        self._fwd = None
        self._dense_fwd = None
        self._dense_contacts = None

    # -------------------------------------------------------- forwards
    @property
    def fwd(self):
        if self._fwd is None:
            self._fwd = NearField(self.anat, self.modes, self.contacts,
                                  self.ip, self.image, self.bp,
                                  self.cache_dir, self.verbose)
        return self._fwd

    @property
    def dense_fwd(self):
        if self._dense_fwd is None:
            extra = dense_points(self.anat, self.contacts, self.ip,
                                 self.cache_dir)
            self._dense_contacts = Contacts.concat([self.contacts, extra])
            self._dense_fwd = NearField(self.anat, self.modes,
                                        self._dense_contacts, self.ip,
                                        self.image, self.bp, self.cache_dir,
                                        self.verbose,
                                        ref_pos=(self.contacts.pos,
                                                 self.contacts.radius))
        return self._dense_fwd

    def summary(self):
        return (f"{self.modality.upper()}: arrays "
                + ", ".join(f"{k} ({len(v)})" for k, v in
                            self.contacts.groups.items())
                + f"; {self.modes.R} depth modes "
                f"({100 * self.modes.captured:.6f}% of current power); "
                f"image factor {self.image:g}")

    # ---------------------------------------------------------- arrays
    def array(self, layout=None):
        """An array by name ('all': every contact)."""
        layout = layout or self.names[0]
        if layout == "all":
            idx = np.arange(self.contacts.n)
        elif isinstance(layout, (list, tuple)):
            idx = np.concatenate([self.contacts.groups[n] for n in layout])
            layout = "+".join(layout)
        else:
            idx = self.contacts.groups[layout]
        return Array(layout, idx, [self.contacts.labels[i] for i in idx],
                     basis=np.eye(len(idx)),
                     info=dict(modality=self.modality, fwd="actual",
                               reference="distant"))

    def dense(self):
        fw = self.dense_fwd
        n = self._dense_contacts.n
        return Array(f"dense{n}", np.arange(n),
                     list(self._dense_contacts.labels), dense=True,
                     basis=np.eye(n),
                     info=dict(modality=self.modality, fwd="dense",
                               reference="distant",
                               n_dense=n - self.contacts.n))

    def _fwd_for(self, arr):
        return self.dense_fwd if arr.info.get("fwd") == "dense" else self.fwd

    # ---------------------------------------------------------- signal
    def signal_terms(self, terms, arr, area):
        """[(G (d, K), spectrum (F,))] for SourceTerms (one per depth
        mode)."""
        fw = self._fwd_for(arr)
        out = []
        for term in terms:
            S = self.modes.spectra(term.g, term.U)          # (R, F)
            Wa = (term.W * area).T                           # (n_v, K)
            for r in range(self.modes.R):
                G = np.asarray(fw.K[r][arr.idx], float) @ Wa
                out.append((arr.basis.T @ G, S[r]))
        return out

    # ----------------------------------------------------------- noise
    def brain_components(self, arr, psd_q=None):
        """Shot (always) and background (psd_q not None) components."""
        fw = self._fwd_for(arr)
        R, ne = self.modes.R, fw.K.shape[1]
        B = arr.basis
        psi = self.modes.psi_shot()
        out = []
        blocks = [("shot", fw.C_shot, psi)]
        if psd_q is not None:
            p = self.modes.p_bg()
            blocks.append(("bg", fw.C_bg, psd_q[None, None] * p[:, None]
                           * np.conj(p[None, :])))
        for group, Cfull, spec in blocks:
            for r in range(R):
                for s in range(R):
                    Crs = Cfull[np.ix_(r * ne + arr.idx, s * ne + arr.idx)]
                    psd = spec[r, s] if r != s else spec[r, s].real
                    out.append(Component(f"{group}{r}{s}", B.T @ Crs @ B,
                                         psd, group))
        return out

    def instrument_components(self, arr, grid, inst):
        """Per-contact instrument noise and the distant reference's own
        noise (common to all channels)."""
        dens = grid.density_to_psd(instrument_density(grid, inst))
        B = arr.basis
        one = B.T @ np.ones(arr.n_electrodes)
        return [Component("instrument", B.T @ B, dens, "instrument"),
                Component("reference", np.outer(one, one), dens,
                          "instrument")]
