"""Perturbed template subjects for α_gen.   [H5]

Real MRIs are out of scope; subjects are perturbations of the template:
* cap placement: rotation of the GSN-256 cap (and reference electrodes)
  about each head axis;
* code location: the code moves along cortex by a 3D displacement
  (Code.relocated: centers stay on the same sulcal bank, pair separation is
  preserved);
* skull conductivity: log-normal around the template value (each subject
  gets its own BEM solution and forward model, minutes on fsaverage, so
  subject sets are tens, not thousands).
Head scaling is not implemented yet (needs scaled surfaces and source
space).

The brain itself (kernels, background amplitude) is the template's for all
subjects: a subject with a more conductive skull has larger EEG.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .modalities import EEG


@dataclass
class Subject:
    index: int
    rotation_deg: np.ndarray
    skull_conductivity: float
    displacement_mm: np.ndarray
    eeg: EEG = None


def make_subjects(model, sp=None):
    """Draw subjects and build their forward models (cached)."""
    sp = sp or model.p.subjects
    rng = np.random.default_rng(sp.seed)
    cond0 = tuple(model.p.head.conductivity)
    out = []
    for i in range(sp.n_subjects):
        rot = rng.normal(0, sp.cap_rotation_sd_deg, 3)
        skull = cond0[1] * float(np.exp(rng.normal(0, sp.skull_cond_sd_log)))
        disp = rng.normal(0, sp.code_shift_sd_mm, 3)
        cond = (cond0[0], skull, cond0[2]) if sp.skull_cond_sd_log > 0 \
            else cond0
        eeg = EEG.from_params(model.anat, model.p.head, model.p.sim,
                              rotation_deg=rot, conductivity=cond, n_scalp=0)
        out.append(Subject(i, rot, skull, disp, eeg))
    return out


def subject_problems(model, code, subjects, arr=None, stage="ceil",
                     sw=None):
    """Per-subject SensorProblems and per-alternative mean terms for a code
    (same array labels in every subject)."""
    layout = arr if isinstance(arr, (str, list, tuple)) or arr is None \
        else arr.labels
    probs, means = [], []
    for s in subjects:
        ms = model.for_subject(s.eeg)
        cs = code.relocated(model.anat, s.displacement_mm) \
            if np.any(s.displacement_mm) else code
        a = ms.array(layout)
        prob = ms.problem(stage, cs, a, sw)
        body = stage in ("body", "ceil") and (sw is None or sw.body_signal)
        means.append(ms.sensor_terms(cs, a, contrasts=False, body=body))
        probs.append(prob)
    return probs, means


def gen_budget(model, code, subjects, arr=None, stage="ceil", sw=None):
    """α_gen⁰ and α_genᵃ for a pair code over subjects."""
    from ..decode.observers import alpha_gen
    probs, means = subject_problems(model, code, subjects, arr, stage, sw)
    res = alpha_gen(probs, means)
    res["n_subjects"] = len(subjects)
    return res
