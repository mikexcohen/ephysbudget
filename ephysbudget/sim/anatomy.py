"""Cortical source space, ROI, distances.   [H1; ROI is CODE]

One source per cortical vertex, oriented along the outward surface normal
(pia-ward), which is the apical axis of pyramidal cells; the kernels' +z axis
maps onto it. Each vertex represents ``area[v]`` mm^2 of cortex, so neuron
counts are density x area.

Sources:
* 'fsaverage': template MRI (MNE), ico3/ico4/ico5 source spaces on the white
  surface, sources closer than ``mindist_mm`` to the inner skull dropped.
* 'sphere': synthetic folded cortex inside a 3-shell sphere (no downloads;
  tests and development only; not anatomically meaningful).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..params import repo_path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import ConvexHull, cKDTree

# sphere head geometry (shared with modalities.py)
SPHERE_HEAD_RADIUS_MM = 90.0
SPHERE_REL_RADII = (0.88, 0.93, 1.0)        # inner skull, outer skull, scalp


def subjects_dir(cache_dir):
    """FreeSurfer subjects dir inside the cache (fsaverage downloaded once)."""
    return repo_path(cache_dir) / "mne_data"


def fetch_fsaverage(cache_dir):
    import mne
    sd = subjects_dir(cache_dir)
    sd.mkdir(parents=True, exist_ok=True)
    fs_dir = Path(mne.datasets.fetch_fsaverage(subjects_dir=sd,
                                               verbose=False))
    return fs_dir


def _hash(d):
    return hashlib.md5(json.dumps(d, sort_keys=True, default=str)
                       .encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------
class Anatomy:
    """Cortical source space.

    pos (n, 3) mm; nn (n, 3) outward normals; area (n,) mm^2; hemi (n,)
    0 = left, 1 = right; tris (m, 3) mesh triangles; labels (n,) index into
    label_names (-1 = none); roi (n,) bool, where codes may live [CODE].
    meta['vertno'] holds the FreeSurfer vertex numbers per hemisphere
    (fsaverage) so that forward models use exactly these sources.
    """

    def __init__(self, pos, nn, area, hemi, tris, labels, label_names,
                 meta=None, roi=None):
        self.pos = np.asarray(pos, float)
        self.nn = np.asarray(nn, float)
        self.area = np.asarray(area, float)
        self.hemi = np.asarray(hemi, int)
        self.tris = np.asarray(tris, int).reshape(-1, 3)
        self.labels = np.asarray(labels, int)
        self.label_names = list(label_names)
        self.meta = dict(meta or {})
        self.roi = (np.zeros(len(self.pos), bool) if roi is None
                    else np.asarray(roi, bool))
        self._graph = None

    # ------------------------------------------------------------- basics
    @property
    def n(self):
        return len(self.pos)

    @property
    def roi_idx(self):
        return np.flatnonzero(self.roi)

    @property
    def spacing_mm(self):
        """Typical vertex spacing, sqrt(mean vertex area)."""
        return float(np.sqrt(self.area.mean()))

    def key(self):
        """Short hash identifying this source space (for caches)."""
        h = hashlib.md5(np.ascontiguousarray(self.pos).tobytes()
                        + self.area.tobytes()).hexdigest()
        return h[:10]

    def summary(self):
        return (f"Anatomy[{self.meta.get('source')}, "
                f"{self.meta.get('spacing', '')}]: {self.n} sources, spacing "
                f"{self.spacing_mm:.2f} mm, cortex {self.area.sum() / 100:.0f}"
                f" cm^2; ROI {self.roi.sum()} vertices, "
                f"{self.area[self.roi].sum():.0f} mm^2")

    # ------------------------------------------------------------- ROI
    def set_roi(self, roi_labels=(), zmax_mm=np.inf):
        """ROI = union of named labels, below zmax (fsaverage). The sphere
        head has a single synthetic label 'roi'."""
        if self.meta.get("source") == "sphere":
            roi = self.labels == self.label_names.index("roi")
        else:
            missing = [n for n in roi_labels if n not in self.label_names]
            if missing:
                raise KeyError(f"labels not found: {missing}")
            ids = [self.label_names.index(n) for n in roi_labels]
            roi = np.isin(self.labels, ids) & (self.pos[:, 2] < zmax_mm)
        self.roi = roi
        return self

    def near(self, mask_or_idx, margin_mm):
        """Indices of sources within margin_mm (Euclidean) of a set."""
        m = np.asarray(mask_or_idx)
        idx = np.flatnonzero(m) if m.dtype == bool else m
        d, _ = cKDTree(self.pos[idx]).query(self.pos)
        return np.flatnonzero(d <= margin_mm)

    # ------------------------------------------------------- distances
    def euclidean_from(self, i):
        return np.linalg.norm(self.pos - self.pos[i], axis=1)

    @property
    def graph(self):
        """Sparse mesh graph, Euclidean edge lengths (mm)."""
        if self._graph is None:
            t = self.tris
            e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
            w = np.linalg.norm(self.pos[e[:, 0]] - self.pos[e[:, 1]], axis=1)
            g = sp.coo_matrix((w, (e[:, 0], e[:, 1])),
                              shape=(self.n, self.n)).tocsr()
            self._graph = g.maximum(g.T)
        return self._graph

    def geodesic_from(self, i, limit=np.inf):
        """Approximate geodesic distance (mm) along the mesh."""
        return dijkstra(self.graph, directed=False, indices=int(i),
                        limit=limit)

    def roi_center(self):
        idx = self.roi_idx
        c = self.pos[idx].mean(0)
        return int(idx[np.argmin(np.linalg.norm(self.pos[idx] - c, axis=1))])

    # ------------------------------------------------------------- io
    def save(self, path):
        np.savez_compressed(path, pos=self.pos, nn=self.nn, area=self.area,
                            hemi=self.hemi, tris=self.tris,
                            labels=self.labels,
                            label_names=np.array(self.label_names),
                            meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        return cls(d["pos"], d["nn"], d["area"], d["hemi"], d["tris"],
                   d["labels"], list(d["label_names"]),
                   json.loads(str(d["meta"])))

    # ------------------------------------------------------ constructors
    @classmethod
    def from_params(cls, head, code, cache_dir="cache", n_jobs=1):
        """Build or load the source space (HeadParams), then set the ROI
        (CodeParams)."""
        cache = repo_path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        if head.source == "fsaverage":
            keyd = dict(source="fsaverage", spacing=head.spacing,
                        mindist=head.mindist_mm)
        elif head.source == "sphere":
            keyd = dict(source="sphere", n=head.sphere_n_points,
                        r=head.sphere_radius_mm, a=head.sphere_fold_amp_mm,
                        f=head.sphere_fold_freq, mindist=head.mindist_mm)
        else:
            raise ValueError(f"unknown head source {head.source!r}")
        fname = cache / f"anatomy_{head.source}_{_hash(keyd)}.npz"
        if fname.exists():
            anat = cls.load(fname)
        else:
            anat = (cls._build_fsaverage(head, cache_dir, n_jobs)
                    if head.source == "fsaverage"
                    else cls._build_sphere(head))
            anat.save(fname)
        return anat.set_roi(code.roi_labels, code.roi_zmax_mm)

    # .....................................................................
    @classmethod
    def _build_fsaverage(cls, head, cache_dir, n_jobs=1):
        import mne
        fs_dir = fetch_fsaverage(cache_dir)
        sd = fs_dir.parent
        if head.spacing == "ico5":
            src = mne.read_source_spaces(
                fs_dir / "bem" / "fsaverage-ico-5-src.fif", verbose=False)
        else:
            src = mne.setup_source_space("fsaverage", spacing=head.spacing,
                                         subjects_dir=sd, add_dist=False,
                                         verbose=False)
        # drop sources too close to the inner skull: let MNE decide with a
        # one-electrode dummy forward (public API, exact surface distance)
        info = mne.create_info(["dummy"], 1000.0, "eeg")
        info.set_montage(mne.channels.make_dig_montage(
            ch_pos=dict(dummy=[0.0, 0.0, 0.1]), coord_frame="head"))
        bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
        fwd = mne.make_forward_solution(info, trans="fsaverage", src=src,
                                        bem=bem, eeg=True, meg=False,
                                        mindist=head.mindist_mm,
                                        n_jobs=n_jobs, verbose=False)
        labels = mne.read_labels_from_annot("fsaverage", parc="aparc",
                                            subjects_dir=sd, verbose=False)
        names = sorted({lab.name for lab in labels})
        pos, nn, area, hemi, tris, lab_ids, vertnos = [], [], [], [], [], [], []
        offset = 0
        for h, (s_orig, s_fwd) in enumerate(zip(src, fwd["src"])):
            vertno = s_fwd["vertno"]
            vertnos.append(vertno.tolist())
            pos.append(s_orig["rr"][vertno] * 1e3)
            nn.append(s_orig["nn"][vertno])
            area.append(_vertex_areas(s_orig, vertno, fs_dir, h))
            hemi.append(np.full(len(vertno), h))
            if s_orig.get("use_tris") is not None:
                tris.append(_reindex_tris(s_orig["use_tris"], vertno)
                            + offset)
            ids = -np.ones(len(vertno), int)
            for lab in labels:
                if (lab.hemi == "lh") == (h == 0):
                    ids[np.isin(vertno, lab.vertices)] = names.index(lab.name)
            lab_ids.append(ids)
            offset += len(vertno)
        meta = dict(source="fsaverage", spacing=head.spacing,
                    mindist=head.mindist_mm, vertno=vertnos)
        return cls(np.concatenate(pos), np.concatenate(nn),
                   np.concatenate(area), np.concatenate(hemi),
                   np.concatenate(tris), np.concatenate(lab_ids), names, meta)

    # .....................................................................
    @classmethod
    def _build_sphere(cls, head):
        """Fibonacci sphere with radial folds; upper ~60% kept as cortex.
        'Left hemisphere' = x < 0. Label 'roi' is a 25 mm cap on the lower
        left lateral surface."""
        n = head.sphere_n_points
        k = np.arange(n) + 0.5
        phi = np.arccos(1 - 2 * k / n)
        theta = np.pi * (1 + 5 ** 0.5) * k
        u = np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi),
                  np.cos(phi)]
        faces = ConvexHull(u).simplices.copy()
        cen = u[faces].mean(1)
        fn = np.cross(u[faces[:, 1]] - u[faces[:, 0]],
                      u[faces[:, 2]] - u[faces[:, 0]])
        flip = (fn * cen).sum(1) < 0
        faces[flip] = faces[flip][:, ::-1]
        f = head.sphere_fold_freq
        r = head.sphere_radius_mm + head.sphere_fold_amp_mm * (
            np.sin(f * np.pi * u[:, 0]) * np.sin(f * np.pi * u[:, 1])
            * np.cos(f * np.pi * u[:, 2]))
        rr = u * r[:, None]
        inner = SPHERE_HEAD_RADIUS_MM * SPHERE_REL_RADII[0]
        keep = (u[:, 2] > -0.25) & (r < inner - head.mindist_mm)
        new = -np.ones(n, int)
        new[keep] = np.arange(keep.sum())
        faces = new[faces[keep[faces].all(1)]]
        rr = rr[keep]
        nn, area = mesh_normals_areas(rr, faces)
        hemi = (rr[:, 0] > 0).astype(int)
        target = np.array([-0.85, 0.0, 0.25])
        target = target / np.linalg.norm(target) * head.sphere_radius_mm
        labels = np.where(np.linalg.norm(rr - target, axis=1) < 25.0, 0, -1)
        meta = dict(source="sphere", spacing=f"n{n}")
        return cls(rr, nn, area, hemi, faces, labels, ["roi"], meta)


# ---------------------------------------------------------------------------
def mesh_normals_areas(rr, tris):
    """Area-weighted vertex normals and vertex areas (1/3 of incident
    faces)."""
    v0, v1, v2 = rr[tris[:, 0]], rr[tris[:, 1]], rr[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    farea = 0.5 * np.linalg.norm(fn, axis=1)
    nn = np.zeros_like(rr)
    area = np.zeros(len(rr))
    for k in range(3):
        np.add.at(nn, tris[:, k], fn)
        np.add.at(area, tris[:, k], farea / 3.0)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    return nn, area


def _reindex_tris(use_tris, vertno):
    lut = -np.ones(int(max(use_tris.max(), vertno.max())) + 1, int)
    lut[vertno] = np.arange(len(vertno))
    t = lut[use_tris]
    return t[(t >= 0).all(1)]


def _vertex_areas(s, vertno, fs_dir, h):
    """Cortical area (mm^2) per used vertex: full-resolution vertex areas
    assigned to the nearest used vertex (on the FreeSurfer sphere, where the
    ico subdivision is defined)."""
    import mne
    rr_full = s["rr"] * 1e3
    _, a_full = mesh_normals_areas(rr_full, s["tris"])
    sphere_file = Path(fs_dir) / "surf" / f"{'lh' if h == 0 else 'rh'}.sphere"
    coords = (mne.read_surface(sphere_file, verbose=False)[0]
              if sphere_file.exists() else rr_full)
    _, assign = cKDTree(coords[vertno]).query(coords)
    return np.bincount(assign, a_full, minlength=len(vertno))
