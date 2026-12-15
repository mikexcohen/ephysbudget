"""``budget()``: the single API for zooming in, and Shapley attribution.

    from ephysbudget.sim.model import Model
    from ephysbudget.sim import codes
    from ephysbudget.decode.budget import budget
    m = Model()                                   # fsaverage, real kernels
    b = budget(m, codes.patch_pair(m.anat, 10, 15))
    print(b)                                      # d'^2, bits/s, αs in dB

Analyses hold everything at defaults and change one factor's parameters
(``Model.with_``, ``Code.with_``, arrays, ``Switches``).
"""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np

from ..framework import Budget
from ..params import by_tag
from ..sim.model import Model, Switches
from .observers import fisher


def budget(model: Model, code, arr=None, sw: Switches = None, stages=None,
           gen=None, eta=None, neural_share=True):
    """Information budget of a code: Fisher matrix per event at every stage.

    arr: Array, layout name, or None (ArrayParams.layout).
    sw: factor switches (default: realistic).
    gen: α_gen result dict (subjects.gen_budget) to attach.
    eta: η dict (decoders.learning_curve) to attach.
    neural_share: for EEG codes with a body signal, also compute
      Ceil(raw, body code-signal off) / Ceil(raw).
    """
    sw = sw or Switches()
    arr = model._resolve_array(arr)
    stages = stages or model.stages()
    F = {s: fisher(model.problem(s, code, arr, sw)) for s in stages}
    dense = model.dense() if "proj" in stages else model._dense
    info = dict(dim_threshold=model.p.sim.dim_threshold,
                mesh_spacing_mm=model.anat.spacing_mm,
                dense=None if dense is None else dense.describe(),
                eps_uV=model.p.sim.eps_uV,
                band_hz=model.p.sim.band_hz, seed=model.p.sim.seed,
                switches=vars(sw).copy(),
                instrument=(model.p.instrument.electrode
                            if model.branch is None
                            else model.p.intracranial.electrode))
    if neural_share and code.body and "body" in F and sw.body_signal:
        raw_off = fisher(model.problem("body", code, arr,
                                       Switches(**{**vars(sw),
                                                   "body_signal": False})))
        if code.K == 1:
            info["neural_share"] = float(raw_off[0, 0] / F["body"][0, 0])
        info["F_body_neural_only"] = raw_off
    return Budget(code=code.describe(), kind=code.kind,
                  modality=model.modality, array=arr.describe(), F=F,
                  events_per_s=code.events_per_s, prior_cov=code.prior_cov,
                  gen=gen or {}, eta=eta or {}, params=by_tag(model.p),
                  info=info)


# ---------------------------------------------------------------------------
def shapley(value, players):
    """Exact Shapley values. value: frozenset(players) -> float.
    Returns {player: share}; shares sum to value(all) - value(∅)."""
    players = list(players)
    n = len(players)
    cache = {}

    def v(S):
        S = frozenset(S)
        if S not in cache:
            cache[S] = value(S)
        return cache[S]

    out = {}
    for p in players:
        others = [q for q in players if q != p]
        tot = 0.0
        for r in range(n):
            wgt = factorial(r) * factorial(n - r - 1) / factorial(n)
            for S in combinations(others, r):
                tot += wgt * (v(set(S) | {p}) - v(S))
        out[p] = tot
    return out, cache


SHAPLEY_FACTORS = ("background", "instrument", "dense", "cleaning",
                   "body_noise")


def attribution(model: Model, code, arr=None, factors=SHAPLEY_FACTORS,
                stage="ceil", gen=None):
    """Order-free attribution of the ceiling loss over switchable factors.

    v(S) = log Ceil(factors in S at their ideal values); Shapley shares of
    v(all) - v(∅) = log(Ceil(all ideal) / Ceil(realistic)), the total loss
    that the switchable factors account for. Pairs only.
    gen: optional callable Switches -> α_gen to include 'subject_var'
    (α_gen = 1 when ideal).
    Returns dict(shares (natural log units), shares_db, total, ceil_real,
    ceil_ideal, evaluations)."""
    if code.K != 1:
        raise ValueError("attribution is defined for pairs")
    players = list(factors) + (["subject_var"] if gen is not None else [])

    def value(S):
        sw = Switches().ideal(*[s for s in S if s != "subject_var"])
        c = fisher(model.problem(stage, code, arr, sw))[0, 0]
        if gen is not None and "subject_var" not in S:
            c = c * gen(sw)
        return float(np.log(c))

    shares, cache = shapley(value, players)
    total = cache[frozenset(players)] - cache[frozenset()]
    to_db = 10 / np.log(10)
    return dict(shares=shares,
                shares_db={k: v * to_db for k, v in shares.items()},
                total=total, total_db=total * to_db,
                ceil_real=float(np.exp(cache[frozenset()])),
                ceil_ideal=float(np.exp(cache[frozenset(players)])),
                evaluations=len(cache))
