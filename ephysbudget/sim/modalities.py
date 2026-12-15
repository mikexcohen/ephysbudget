"""EEG branch: projection (forward model), dense array, actual arrays.
[H1: α_proj, α_chan]

One BEM forward model (fsaverage, or a 3-shell sphere for tests) for the
whole master electrode set (GSN-256 + reference electrodes + dense scalp
points). Sources have fixed orientation along the outward cortical normal;
the lead field is in µV/nAm.

The ECoG and LFP branches are in sim/intracranial.py (near field of the
laminar currents, not dipoles).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..params import repo_path

import numpy as np

from .anatomy import (Anatomy, SPHERE_HEAD_RADIUS_MM, SPHERE_REL_RADII,
                      fetch_fsaverage)
from .arrays import Master, Array, make_array, dense_array

N_SCALP_MASTER = 2000      # scalp points in the master forward (SIM)


def _rotation(angles_deg):
    ax, ay, az = np.deg2rad(angles_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)],
                   [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0],
                   [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0],
                   [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


# ---------------------------------------------------------------------------
class EEG:
    """EEG branch: master electrode set + lead field.

    L (n_master, n_src) µV/nAm, raw (unreferenced) potentials. Arrays select
    rows and work in reference-free coordinates (arrays.Array)."""
    modality = "eeg"
    has_body = True

    def __init__(self, master: Master, L, meta=None):
        self.master = master
        self.L = np.asarray(L, float)
        self.meta = dict(meta or {})

    def array(self, layout="10-10", extra=()) -> Array:
        return make_array(self.master, layout, extra)

    def dense(self, n_scalp=None) -> Array:
        return dense_array(self.master, n_scalp)

    def lead(self, arr: Array):
        """(d, n_src) lead field in the array's working coordinates."""
        return arr.project(self.L)

    def key(self):
        return self.meta.get("key", "")

    def summary(self):
        m = self.master
        return (f"EEG[{self.meta.get('source')}]: {len(m.gsn_idx)} GSN + "
                f"{len(m.ref_idx)} reference + {len(m.scalp_idx)} scalp "
                f"points; conductivity {self.meta.get('conductivity')}")

    # ------------------------------------------------------------ build
    @classmethod
    def from_params(cls, anat: Anatomy, head, sim, rotation_deg=None,
                    conductivity=None, n_scalp=None, cache_dir=None):
        """Forward model for the master set (cached).

        rotation_deg / conductivity perturb the template (subjects, α_gen):
        the cap (GSN + reference electrodes) is rotated about the head-frame
        origin; scalp points are not used for perturbed subjects
        (n_scalp=0)."""
        cache_dir = repo_path(cache_dir or sim.cache_dir)
        cond = tuple(conductivity or head.conductivity)
        n_scalp = (max(N_SCALP_MASTER, sim.n_dense_scalp)
                   if n_scalp is None else n_scalp)
        rot = tuple(np.round(rotation_deg, 6)) if rotation_deg is not None \
            else (0.0, 0.0, 0.0)
        keyd = dict(anat=anat.key(), cond=cond, n_scalp=n_scalp, rot=rot,
                    bem_ico=head.bem_ico)
        key = hashlib.md5(json.dumps(keyd, sort_keys=True).encode()
                          ).hexdigest()[:10]
        fname = cache_dir / f"eeg_{anat.meta['source']}_{key}.npz"
        if fname.exists():
            return cls.load(fname)
        if anat.meta["source"] == "fsaverage":
            eeg = cls._build_fsaverage(anat, head, sim, cond, n_scalp, rot,
                                       cache_dir)
        else:
            eeg = cls._build_sphere(anat, cond, n_scalp, rot)
        eeg.meta.update(key=key, rotation_deg=rot)
        cache_dir.mkdir(parents=True, exist_ok=True)
        eeg.save(fname)
        return eeg

    @staticmethod
    def _info(master):
        import mne
        dig = mne.channels.make_dig_montage(
            ch_pos={n: p * 1e-3 for n, p in zip(master.names, master.pos)},
            coord_frame="head")
        info = mne.create_info(master.names, 1000.0, "eeg")
        info.set_montage(dig)
        return info

    @classmethod
    def _build_fsaverage(cls, anat, head, sim, cond, n_scalp, rot,
                         cache_dir):
        import mne
        fs_dir = fetch_fsaverage(cache_dir)
        sd = fs_dir.parent
        trans = mne.read_trans(fs_dir / "bem" / "fsaverage-trans.fif")
        # candidate scalp points: outer skin (MRI) -> head frame (mm)
        rr, _ = mne.read_surface(fs_dir / "bem" / "outer_skin.surf")
        head_rr = mne.transforms.apply_trans(
            mne.transforms.invert_transform(trans), rr * 1e-3) * 1e3
        master = Master.build(n_scalp, head_rr)
        R = _rotation(rot)
        cap = np.r_[master.gsn_idx, master.ref_idx]
        master.pos[cap] = master.pos[cap] @ R.T
        if n_scalp == 0:
            master = _drop_scalp(master)
        # source space restricted to the anatomy's vertices
        if anat.meta["spacing"] == "ico5":
            src = mne.read_source_spaces(
                fs_dir / "bem" / "fsaverage-ico-5-src.fif", verbose=False)
        else:
            src = mne.setup_source_space("fsaverage",
                                         spacing=anat.meta["spacing"],
                                         subjects_dir=sd, add_dist=False,
                                         verbose=False)
        for h, s in enumerate(src):
            vn = np.asarray(anat.meta["vertno"][h], int)
            s["inuse"][:] = 0
            s["inuse"][vn] = 1
            s["vertno"] = vn
            s["nuse"] = len(vn)
            if s.get("use_tris") is not None:
                keep = np.isin(s["use_tris"], vn).all(1)
                s["use_tris"] = s["use_tris"][keep]
                s["nuse_tri"] = int(keep.sum())
        if cond == (0.3, 0.006, 0.3):
            bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
        else:
            model = mne.make_bem_model("fsaverage", ico=head.bem_ico,
                                       conductivity=cond, subjects_dir=sd,
                                       verbose=False)
            bem = mne.make_bem_solution(model, verbose=False)
        fwd = mne.make_forward_solution(cls._info(master), trans=trans,
                                        src=src, bem=bem, eeg=True,
                                        meg=False, mindist=0.0,
                                        n_jobs=sim.n_jobs, verbose=False)
        fwd = mne.convert_forward_solution(fwd, surf_ori=True,
                                           force_fixed=True, use_cps=False,
                                           verbose=False)
        n_used = sum(s["nuse"] for s in fwd["src"])
        if n_used != anat.n:
            raise RuntimeError(f"forward used {n_used} of {anat.n} sources")
        # V/(A·m) -> µV/nAm
        L = fwd["sol"]["data"] * 1e-3
        flip = np.sign((fwd["source_nn"] * anat.nn).sum(1))
        L = L * flip[None, :]          # orientation = anatomy's outward nn
        return cls(master, L, dict(source="fsaverage", conductivity=cond))

    @classmethod
    def _build_sphere(cls, anat, cond, n_scalp, rot):
        """3-shell sphere (radii SPHERE_REL_RADII x 90 mm). GSN positions are
        centered and projected radially onto the scalp sphere."""
        import mne
        R_head = SPHERE_HEAD_RADIUS_MM
        import mne as _m
        mont = _m.channels.make_standard_montage("GSN-HydroCel-256")
        info = _m.create_info(mont.ch_names, 1000.0, "eeg")
        info.set_montage(mont)
        c0 = np.array([c["loc"][:3] for c in info["chs"]]).mean(0) * 1e3

        def project(p):
            v = np.asarray(p, float) - c0
            return v / np.linalg.norm(v, axis=1, keepdims=True) * R_head

        n = 4 * max(n_scalp, 1) + 400
        k = np.arange(n) + 0.5
        phi = np.arccos(1 - 2 * k / n)
        theta = np.pi * (1 + 5 ** 0.5) * k
        sv = np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi),
                   np.cos(phi)] * R_head
        master = Master.build(n_scalp, sv, project=project)
        Rm = _rotation(rot)
        cap = np.r_[master.gsn_idx, master.ref_idx]
        master.pos[cap] = master.pos[cap] @ Rm.T
        if n_scalp == 0:
            master = _drop_scalp(master)
        sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0),
                                       head_radius=R_head * 1e-3,
                                       relative_radii=SPHERE_REL_RADII,
                                       sigmas=cond, verbose=False)
        src = mne.setup_volume_source_space(
            pos=dict(rr=anat.pos * 1e-3, nn=anat.nn), verbose=False)
        fwd = mne.make_forward_solution(cls._info(master), trans=None,
                                        src=src, bem=sphere, eeg=True,
                                        meg=False, mindist=0.0,
                                        verbose=False)
        if not fwd["src"][0]["inuse"].all():
            raise RuntimeError("sphere forward dropped sources")
        Lfree = fwd["sol"]["data"].reshape(master.n, -1, 3)
        L = np.einsum("csk,sk->cs", Lfree, anat.nn) * 1e-3
        return cls(master, L, dict(source="sphere", conductivity=cond))

    # ------------------------------------------------------------- io
    def save(self, path):
        m = self.master
        np.savez_compressed(path, L=self.L, names=np.array(m.names),
                            pos=m.pos, kind=m.kind,
                            fiducials=json.dumps({k: v.tolist() for k, v in
                                                  m.fiducials.items()}),
                            meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        fid = {k: np.array(v) for k, v in
               json.loads(str(d["fiducials"])).items()}
        master = Master(list(d["names"]), d["pos"], d["kind"], fid)
        return cls(master, d["L"], json.loads(str(d["meta"])))


def _drop_scalp(master):
    keep = master.kind != "scalp"
    return Master([n for n, k in zip(master.names, keep) if k],
                  master.pos[keep], master.kind[keep], master.fiducials)
