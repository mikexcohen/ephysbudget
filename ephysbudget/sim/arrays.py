"""Electrode arrays: GSN-256 master montage, layouts, dense virtual arrays,
reference-free coordinates, truncated range(L) basis.   [H1, α_chan/α_proj]

EEG
* The **master** electrode set is GSN-HydroCel-256 + EOG/EMG reference
  electrodes + dense scalp points (farthest-point ordered, so the first n
  are a nested, roughly uniform subset). One forward model is computed for
  the whole master set; every array is a selection of its rows.
* Every **actual array** is a subset of the GSN-256 electrodes (+ optional
  reference electrodes). Standard 10-20/10-10 and consumer layouts map to
  the nearest GSN-256 electrodes.
* A **dense virtual array** is GSN-256 + all reference electrodes + n scalp
  points, so it is a superset of every actual array and α_chan <= 1 holds
  exactly.

Reference-free coordinates: data over an array's n electrodes (reference
electrode included) are represented by Q^T x with Q (n x n-1) an orthonormal
basis orthogonal to the all-ones vector. This carries exactly the
information of any single-electrode or average reference without rank
deficiency; iid electrode noise stays iid.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

# 10-10 / 10-20 / consumer layouts as standard electrode names; 'ref' is the
# reference electrode (counted as an electrode of the array).
TEN_TWENTY = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
              "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
LAYOUTS = {
    "10-20": dict(names=TEN_TWENTY, montage="standard_1020"),
    "10-10": dict(names=None, montage="biosemi64"),    # all 64 positions
    "muse": dict(names=["TP9", "AF7", "AF8", "TP10", "Fpz"],
                 montage="standard_1020"),            # Fpz = reference
    "emotiv14": dict(names=["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2",
                            "P8", "T8", "FC6", "F4", "F8", "AF4", "P3"],
                     montage="standard_1020"),        # P3 = CMS reference
    # OpenBCI Cyton (8) and Cyton + Daisy (16) default positions. Unlike
    # muse and emotiv14, these list only the recording electrodes, not the
    # reference (SRB, usually an ear clip), so in reference-free coordinates
    # 8 electrodes give 7 channels, one fewer than the device.
    "openbci8": dict(names=["Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1",
                            "O2"], montage="standard_1020"),
    "openbci16": dict(names=["Fp1", "Fp2", "F7", "F3", "F4", "F8", "C3",
                             "C4", "T7", "T8", "P7", "P3", "P4", "P8", "O1",
                             "O2"], montage="standard_1020"),
    "biosemi32": dict(names=None, montage="biosemi32"),
    "biosemi128": dict(names=None, montage="biosemi128"),
}

# EOG / EMG reference electrodes, offsets (mm, head frame: x -> RPA,
# y -> nasion, z up) from the nasion (EOG) or the preauricular points
# (masseter). Approximate placeholders; MNE projects them onto the scalp.
REFERENCE_ELECTRODES = {
    "IO1": ("nasion", (-32.0, -10.0, -40.0)),   # left infraorbital
    "IO2": ("nasion", (32.0, -10.0, -40.0)),
    "LO1": ("nasion", (-52.0, -20.0, -18.0)),   # left outer canthus
    "LO2": ("nasion", (52.0, -20.0, -18.0)),
    "MAS1": ("lpa", (10.0, 25.0, -35.0)),       # left masseter
    "MAS2": ("rpa", (-10.0, 25.0, -35.0)),
}


# ---------------------------------------------------------------------------
def ref_free_basis(n):
    """Deterministic orthonormal basis (n x n-1) of the complement of the
    all-ones vector (Householder reflection of e1 onto ones/sqrt(n))."""
    if n < 2:
        raise ValueError("an array needs at least 2 electrodes")
    v = np.zeros(n)
    v[0] = 1.0
    v -= np.ones(n) / np.sqrt(n)
    nv = np.linalg.norm(v)
    H = np.eye(n) if nv < 1e-15 else np.eye(n) - 2 * np.outer(v, v) / nv ** 2
    return H[:, 1:]


def farthest_point_order(pos, start=None, n=None):
    """Greedy farthest-point ordering of points (nested, roughly uniform
    subsets). Starts from the most superior point by default."""
    pos = np.asarray(pos, float)
    n = len(pos) if n is None else min(n, len(pos))
    i0 = int(np.argmax(pos[:, 2])) if start is None else int(start)
    order = [i0]
    d = np.linalg.norm(pos - pos[i0], axis=1)
    for _ in range(n - 1):
        j = int(np.argmax(d))
        order.append(j)
        d = np.minimum(d, np.linalg.norm(pos - pos[j], axis=1))
    return np.array(order)


# ---------------------------------------------------------------------------
@dataclass
class Master:
    """All candidate EEG sensor positions with one shared forward model.

    names (n,), pos (n, 3) mm in the head frame, kind (n,) in {'gsn',
    'ref', 'scalp'}. Scalp points are farthest-point ordered.
    """
    names: list
    pos: np.ndarray
    kind: np.ndarray
    fiducials: dict = field(default_factory=dict)   # name -> (3,) mm

    def __post_init__(self):
        self.pos = np.asarray(self.pos, float)
        self.kind = np.asarray(self.kind)
        self._index = {n: i for i, n in enumerate(self.names)}

    @property
    def n(self):
        return len(self.names)

    def idx(self, names):
        return np.array([self._index[n] for n in names], int)

    @property
    def gsn_idx(self):
        return np.flatnonzero(self.kind == "gsn")

    @property
    def ref_idx(self):
        return np.flatnonzero(self.kind == "ref")

    @property
    def scalp_idx(self):
        return np.flatnonzero(self.kind == "scalp")

    # ------------------------------------------------------- constructors
    @classmethod
    def build(cls, n_scalp, scalp_vertices, project=None,
              coverage_mm=25.0):
        """Master set from the GSN-256 montage (MNE, head frame), the
        reference electrodes, and candidate scalp vertices (head frame, mm).

        ``project``: optional function mapping head-frame positions onto the
        scalp (sphere head). Scalp candidates farther than coverage_mm from
        any GSN electrode are dropped (no electrodes go there)."""
        import mne
        mont = mne.channels.make_standard_montage("GSN-HydroCel-256")
        info = mne.create_info(mont.ch_names, 1000.0, "eeg")
        info.set_montage(mont)
        gsn = np.array([c["loc"][:3] for c in info["chs"]]) * 1e3
        fid = {mne.io.constants.FIFF.FIFFV_POINT_LPA: "lpa",
               mne.io.constants.FIFF.FIFFV_POINT_NASION: "nasion",
               mne.io.constants.FIFF.FIFFV_POINT_RPA: "rpa"}
        fids = {fid[d["ident"]]: np.array(d["r"]) * 1e3
                for d in info["dig"] if d["ident"] in fid
                and d["kind"] == mne.io.constants.FIFF.FIFFV_POINT_CARDINAL}
        refs = np.array([fids[a] + np.array(o)
                         for a, o in REFERENCE_ELECTRODES.values()])
        if project is not None:
            gsn, refs = project(gsn), project(refs)
        sv = np.asarray(scalp_vertices, float)
        d, _ = cKDTree(gsn).query(sv)
        sv = sv[d < coverage_mm]
        if n_scalp > len(sv):
            warnings.warn(f"only {len(sv)} scalp candidates available")
        order = farthest_point_order(sv, n=n_scalp)
        scalp = sv[order]
        names = (list(mont.ch_names) + list(REFERENCE_ELECTRODES)
                 + [f"S{i:04d}" for i in range(len(scalp))])
        kind = (["gsn"] * len(gsn) + ["ref"] * len(refs)
                + ["scalp"] * len(scalp))
        return cls(names, np.vstack([gsn, refs, scalp]), np.array(kind),
                   fids)


# ---------------------------------------------------------------------------
@dataclass
class Array:
    """A set of master electrodes (indices) in reference-free coordinates.

    ``basis`` (n_el x d) maps channel space to the array's working
    coordinates: the ref-free basis Q (d = n - 1), or Q @ U_r for a dense
    array in a truncated range(L) basis (d = r).
    """
    name: str
    idx: np.ndarray
    labels: list
    dense: bool = False
    basis: np.ndarray = None
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.idx = np.asarray(self.idx, int)
        if self.basis is None:
            self.basis = ref_free_basis(len(self.idx))

    @property
    def n_electrodes(self):
        return len(self.idx)

    @property
    def d(self):
        return self.basis.shape[1]

    def project(self, X_master):
        """Rows of a master-indexed matrix -> working coordinates."""
        return self.basis.T @ np.asarray(X_master)[self.idx]

    def to_channels(self, y):
        """(d, ...) working coords -> (n_el, ...) average-referenced data."""
        return np.tensordot(self.basis, y, axes=(1, 0))

    def describe(self):
        return dict(name=self.name, n_electrodes=self.n_electrodes, d=self.d,
                    dense=self.dense, **self.info)


# ---------------------------------------------------------------------------
def _standard_positions(montage):
    import mne
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        mont = mne.channels.make_standard_montage(montage)
    info = mne.create_info(mont.ch_names, 1000.0, "eeg")
    info.set_montage(mont)
    return mont.ch_names, np.array([c["loc"][:3] for c in info["chs"]]) * 1e3


def _directions(pos):
    c = pos.mean(0)
    c[2] = np.percentile(pos[:, 2], 25)       # sphere center below vertex
    v = pos - c
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def make_array(master: Master, layout="10-10", extra=()):
    """Actual EEG array from a named layout (see LAYOUTS / ArrayParams).

    'gsn256'; '10-20'; '10-10'; 'muse'; 'emotiv14'; 'openbci8';
    'openbci16'; 'biosemi32'; 'biosemi128'; 'n<k>' (k GSN electrodes by
    farthest-point sampling); '<layout>+fp<k>' (a layout extended to k
    electrodes by farthest-point sampling); a list of GSN names.
    ``extra``: reference-electrode names to add (e.g. EOG)."""
    gsn = master.gsn_idx
    if isinstance(layout, (list, tuple)):
        idx = master.idx(layout)
        name = f"custom{len(idx)}"
    elif layout == "gsn256":
        idx, name = gsn, "gsn256"
    elif re.fullmatch(r"n\d+", layout):
        k = int(layout[1:])
        idx = gsn[farthest_point_order(master.pos[gsn], n=k)]
        name = layout
    elif re.fullmatch(r".+\+fp\d+", layout):
        # a named layout extended to k electrodes by farthest-point sampling
        base, k = layout.rsplit("+fp", 1)
        idx = list(make_array(master, base).idx)
        d = np.min(np.linalg.norm(master.pos[gsn][:, None]
                                  - master.pos[idx][None], axis=-1), 1)
        while len(idx) < int(k):
            j = int(np.argmax(d))
            idx.append(gsn[j])
            d = np.minimum(d, np.linalg.norm(master.pos[gsn]
                                             - master.pos[gsn[j]], axis=1))
        name = layout
    elif layout in LAYOUTS:
        spec = LAYOUTS[layout]
        names, pos = _standard_positions(spec["montage"])
        if spec["names"] is not None:
            sel = [names.index(n) for n in spec["names"]]
            names, pos = [names[i] for i in sel], pos[sel]
        # one-to-one assignment to GSN electrodes minimizing the angular
        # distance (directions from each montage's center)
        from scipy.optimize import linear_sum_assignment
        cost = np.arccos(np.clip(_directions(pos)
                                 @ _directions(master.pos[gsn]).T, -1, 1))
        rows, j = linear_sum_assignment(cost)
        j = j[np.argsort(rows)]
        idx, name = gsn[j], layout
    else:
        raise ValueError(f"unknown layout {layout!r}")
    idx = np.asarray(idx, int)
    if extra:
        idx = np.concatenate([idx, master.idx(list(extra))])
        name += "+" + "+".join(extra)
    return Array(name, idx, [master.names[i] for i in idx])


def region_array(master: Master, center_name, radius_mm):
    """All GSN electrodes within radius_mm of a GSN electrode (regional
    dense arrays)."""
    gsn = master.gsn_idx
    c = master.pos[master.idx([center_name])[0]]
    idx = gsn[np.linalg.norm(master.pos[gsn] - c, axis=1) <= radius_mm]
    return Array(f"region-{center_name}-{radius_mm:g}mm", idx,
                 [master.names[i] for i in idx])


def dense_array(master: Master, n_scalp=None):
    """Dense virtual array: GSN-256 + reference electrodes + the first
    n_scalp scalp points (default: all)."""
    sc = master.scalp_idx
    n_scalp = len(sc) if n_scalp is None else min(n_scalp, len(sc))
    idx = np.concatenate([master.gsn_idx, master.ref_idx, sc[:n_scalp]])
    return Array(f"dense{len(idx)}", idx, [master.names[i] for i in idx],
                 dense=True, info=dict(n_scalp=int(n_scalp)))


def truncated_basis(arr: Array, C_brain, eps_var, tol):
    """Truncated range(L) basis for a dense array, in place.

    C_brain: (d, d) band-integrated brain signal+noise covariance in the
    array's ref-free coordinates (all brain-generated components). Keeps the
    eigen-directions whose power exceeds tol x the eps floor power
    (eps_var, same band integration). Everything brain-generated lies in
    range(L) = range(C_brain); the dropped directions carry brain power
    below tol x eps and therefore negligible information."""
    lam, U = np.linalg.eigh(0.5 * (C_brain + C_brain.T))
    keep = lam > tol * eps_var
    U = U[:, keep][:, ::-1]
    arr.basis = arr.basis @ U
    arr.info.update(rank=int(keep.sum()), dense_tol=tol)
    return arr
