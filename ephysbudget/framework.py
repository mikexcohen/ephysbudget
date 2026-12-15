"""Canonical names of the framework and the Budget.

Stages, factors and hypothesis tags are defined here once; everything else
refers to these names. The ``Budget`` dataclass is the common result object:
the Fisher matrix of the code at every stage (per event), the derived αs (in
d'^2 and dB), bits, the after-ceiling factors (α_gen, η), A and data needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
TAGS = {
    "CODE": "assumptions about the code (independent variable)",
    "H1": "physics of generation and measurement",
    "H2": "measurement noise (sensors, amplifiers)",
    "H3": "code-unrelated activity: background brain activity; body "
          "signals and their cleaning",
    "H4": "algorithms: decoder / processing / training data",
    "H5": "generalization across people",
    "SIM": "numerical settings",
}

# stage names in budget order
STAGES = ("neur", "dip", "bg", "proj", "chan", "noise", "body", "ceil")

# display names where they differ from the code names
STAGE_LABEL = {"neur": "ℑ"}

STAGE_DOC = {
    "neur": "ℑ: spike trains of all coding neurons (Poisson)",
    "dip": "laminar CSD at every vertex near the ROI + local shot noise",
    "bg": "same + background brain activity",
    "proj": "dense virtual array on the measurement surface",
    "chan": "actual array (montage subset)",
    "noise": "actual array + instrument noise",
    "body": "actual array, raw: + body signal and body noise (EEG)",
    "ceil": "actual array after cleaning before storage (EEG)",
}


@dataclass(frozen=True)
class Factor:
    key: str            # short ASCII name
    name: str           # display name
    num: Optional[str]  # stage in the numerator
    den: Optional[str]  # stage in the denominator
    tag: str
    doc: str


FACTORS = {
    "dip": Factor("dip", "α_dip", "dip", "neur", "H1",
                  "spikes -> population currents (pooling, synchrony, "
                  "participation) + intrinsic shot noise"),
    "bg": Factor("bg", "α_bg", "bg", "dip", "H3",
                 "masking by background brain activity"),
    "proj": Factor("proj", "α_proj", "proj", "bg", "H1",
                   "projection to the measurement surface (dense field); "
                   "for EEG/ECoG includes the dipole collapse"),
    "chan": Factor("chan", "α_chan", "chan", "proj", "H1",
                   "actual channels vs the dense field"),
    "noise": Factor("noise", "α_noise", "noise", "chan", "H2",
                    "instrument noise"),
    "body": Factor("body", "α_body", "body", "noise", "H3",
                   "net effect of the body (may exceed 1)"),
    "clean": Factor("clean", "α_clean", "ceil", "body", "H3",
                    "cleaning before storage (<= 1)"),
    "gen": Factor("gen", "α_gen", None, None, "H5",
                  "generalization to new users (zero-shot / adapted)"),
    "eta": Factor("eta", "η", None, None, "H4",
                  "decoder efficiency, η_class x η_data"),
}
SENSOR_FACTORS = ("dip", "bg", "proj", "chan", "noise", "body", "clean")

# names allowed as a parameter's 'factor' (params.P)
FACTOR_NAMES = ("ℑ",) + tuple(f.name for f in FACTORS.values()) + ("—",)

# colours as in Framework.svg: purple = physics, teal = noise, gray = rest
# (the body branch is H3 but gray: it adds signal as well as noise)
PURPLE, TEAL, GRAY, DARK = "#534AB7", "#0F6E56", "#888780", "#2C2C2A"
TAG_COLORS = {"H1": PURPLE, "H2": TEAL, "H3": TEAL, "CODE": DARK,
              "H4": GRAY, "H5": GRAY, "SIM": GRAY}
FACTOR_COLORS = {k: GRAY if k in ("body", "clean") else TAG_COLORS[f.tag]
                 for k, f in FACTORS.items()}


def factor(key):
    """Factor by short key ('dip') or display name ('α_dip')."""
    if key in FACTORS:
        return FACTORS[key]
    for f in FACTORS.values():
        if f.name == key:
            return f
    raise KeyError(key)


def to_db(alpha):
    """10 log10(α)."""
    return 10.0 * np.log10(np.asarray(alpha, float))


# ---------------------------------------------------------------------------
def pairwise_from_gram(G):
    """Pairwise d'^2 matrix (n_alt x n_alt) from the Gram matrix of the
    contrasts vs alternative 0 (K = n_alt - 1)."""
    G = np.atleast_2d(G)
    K = G.shape[0]
    E = np.zeros((K + 1, K + 1))
    E[1:, 1:] = G
    d = np.diag(E)
    return d[:, None] + d[None, :] - 2 * E


@dataclass
class Budget:
    """Information budget of one code for one modality and array.

    ``F[stage]`` is the K x K Fisher matrix per event (K = 1 for a pair:
    F = d'^2). For discrete codes with n_alt > 2 it is the Gram matrix of the
    contrasts vs alternative 0; ``pairwise(stage)`` gives all pairwise d'^2.
    For latent codes it is the Fisher matrix of the latents.
    """
    code: dict
    kind: str                       # 'discrete' | 'latent'
    modality: str
    array: dict
    F: dict                         # stage -> (K, K)
    events_per_s: float = 1.0
    prior_cov: Optional[np.ndarray] = None
    gen: dict = field(default_factory=dict)   # 'zero_shot', 'adapted', ...
    eta: dict = field(default_factory=dict)   # 'class', 'data', ...
    params: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)  # numerics, neural share, ...

    # ------------------------------------------------------------ access
    @property
    def K(self):
        return next(iter(self.F.values())).shape[0]

    @property
    def stages(self):
        return [s for s in STAGES if s in self.F]

    @property
    def is_pair(self):
        return self.kind == "discrete" and self.K == 1

    def d2(self, stage):
        """d'^2 per event (pairs), else the Fisher/Gram matrix."""
        F = self.F[stage]
        return float(F[0, 0]) if self.is_pair else F

    def pairwise(self, stage):
        if self.kind != "discrete":
            raise ValueError("pairwise d'^2 is defined for discrete codes")
        return pairwise_from_gram(self.F[stage])

    def rate(self, stage):
        """d'^2 per second (pairs) or Fisher matrix per second."""
        return self.d2(stage) * self.events_per_s

    # ------------------------------------------------------------ factors
    def alpha(self, key):
        """α of one factor in d'^2 units. Pairs: a number. Multiclass: the
        pairwise ratio matrix (NaN on the diagonal). Latent codes have no
        scalar α; compare bits or Fisher spectra instead."""
        if key in ("gen", "α_gen"):
            return self.gen
        if key in ("eta", "η"):
            return self.eta.get("eta")
        f = factor(key)
        if f.num not in self.F or f.den not in self.F:
            return None
        if self.is_pair:
            return self.d2(f.num) / self.d2(f.den)
        if self.kind == "discrete":
            with np.errstate(invalid="ignore", divide="ignore"):
                return self.pairwise(f.num) / self.pairwise(f.den)
        raise ValueError("α is defined for pairwise comparisons; use "
                         "bits() / eigenvalues for latent codes")

    def alphas(self):
        """{factor key: α} for the sensor-chain factors present."""
        return {k: self.alpha(k) for k in SENSOR_FACTORS
                if FACTORS[k].num in self.F and FACTORS[k].den in self.F}

    def alpha_db(self, key):
        return to_db(self.alpha(key))

    @property
    def ceil(self):
        return self.d2("ceil")

    # ------------------------------------------------------------- bits
    def bits(self, stage):
        """Bits per event at a stage (never from summed d'^2)."""
        from .decode import information as inf
        F = self.F[stage]
        if self.kind == "latent":
            return inf.bits_latent(F, self.prior_cov)
        if self.K == 1:
            return float(inf.bits_binary(F[0, 0]))
        return inf.bits_multiclass(F, seed=0)

    def bits_per_s(self, stage):
        return self.bits(stage) * self.events_per_s

    def eigvals(self, stage):
        """Fisher eigenvalues (descending), whitened by the prior for
        latent codes: eig(Σz F)."""
        F = self.F[stage]
        if self.kind == "latent" and self.prior_cov is not None:
            L = np.linalg.cholesky(self.prior_cov)
            F = L.T @ F @ L
        return np.sort(np.linalg.eigvalsh(F))[::-1]

    def dims(self, stage, threshold=None):
        thr = self.info.get("dim_threshold", 1.0) if threshold is None \
            else threshold
        return int((self.eigvals(stage) > thr).sum())

    # ------------------------------------------------------- after ceil
    @property
    def A(self):
        """Achieved d'^2/s = Ceil * α_gen * η (pairs); None if η unknown.
        Uses the zero-shot α_gen if available, else 1."""
        eta = self.eta.get("eta")
        if eta is None or not self.is_pair:
            return None
        g = self.gen.get("zero_shot", 1.0)
        return self.rate("ceil") * g * eta

    def data_needed(self, d2_target=1.0, which="ceil", gen=None):
        """Seconds of data for a target d'^2 (pairs).

        which='ceil': ideal calibrated decoder; 'gen': with α_gen (variant
        `gen`, 'zero_shot' (default) or 'adapted'); 'A': achieved."""
        if which == "ceil":
            r = self.rate("ceil")
        elif which == "gen":
            r = self.rate("ceil") * self.gen[gen or "zero_shot"]
        elif which == "A":
            r = self.A
        else:
            raise ValueError(which)
        return d2_target / r if r else np.inf

    # ------------------------------------------------------------ report
    def table(self):
        lines = [f"Budget: {self.code.get('label', '')} | {self.modality} "
                 f"{self.array.get('name', '')} "
                 f"({self.array.get('n_electrodes', '?')} el.) | "
                 f"{self.kind}, K={self.K}, {self.events_per_s:g} events/s"]
        if self.is_pair:
            lines.append(f"  {'stage':6s} {'d2/event':>11s} {'bits/s':>8s}"
                         f"   factor        dB")
            prev = None
            for s in self.stages:
                row = (f"  {s:6s} {self.d2(s):11.4g} "
                       f"{self.bits_per_s(s):8.3f}")
                if prev is not None:
                    f = [f for f in FACTORS.values()
                         if f.num == s and f.den == prev]
                    if f:
                        a = self.alpha(f[0].key)
                        row += f"   {f[0].name:9s} {to_db(a):7.2f}"
                lines.append(row)
                prev = s
        else:
            for s in self.stages:
                lines.append(f"  {s:6s} bits/s {self.bits_per_s(s):8.3f}"
                             f"  dims {self.dims(s)}")
        for k, v in self.gen.items():
            if np.isscalar(v):
                lines.append(f"  α_gen[{k}] = {v:.3g} ({to_db(v):.2f} dB)")
        if self.eta:
            lines.append("  η: " + ", ".join(
                f"{k}={v:.3g}" for k, v in self.eta.items()
                if np.isscalar(v) and not isinstance(v, str)))
        for k in ("neural_share",):
            if k in self.info:
                lines.append(f"  {k} = {self.info[k]:.3g}")
        return "\n".join(lines)

    def __str__(self):
        return self.table()
