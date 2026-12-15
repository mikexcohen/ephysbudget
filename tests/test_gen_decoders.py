"""α_gen (perturbed subjects) and empirical decoders (sphere, toy
kernels)."""
import numpy as np
import pytest

from ephysbudget.sim.subjects import make_subjects, gen_budget
from ephysbudget.decode.decoders import learning_curve, raudys_pikelis
from ephysbudget.decode.observers import fisher_features


@pytest.fixture(scope="module")
def subjects(model):
    return make_subjects(model, model.p.subjects.__class__(
        n_subjects=4, cap_rotation_sd_deg=4.0, code_shift_sd_mm=4.0,
        skull_cond_sd_log=0.2))


def test_alpha_gen_bounds(model, pair, subjects):
    res = gen_budget(model, pair, subjects, arr="10-20")
    assert 0 < res["zero_shot"] <= 1 + 1e-9
    assert 0 < res["adapted"] <= 1 + 1e-9
    assert np.all(res["d2_adapted"] <= res["ideal"] * (1 + 1e-9))
    assert np.all(res["d2_zero_shot"] <= res["ideal"] * (1 + 1e-9))


def test_alpha_gen_identical_subjects(model, pair):
    subs = make_subjects(model, model.p.subjects.__class__(
        n_subjects=3, cap_rotation_sd_deg=0.0, code_shift_sd_mm=0.0,
        skull_cond_sd_log=0.0))
    res = gen_budget(model, pair, subs, arr="10-20")
    assert res["zero_shot"] == pytest.approx(1.0, rel=1e-6)
    assert res["adapted"] == pytest.approx(1.0, rel=1e-6)


def test_alpha_gen_one_to_one(model, pair, subjects):
    """n_train = 1 is the decoder of one other subject, w = Σ_j^-1 Δ_j."""
    from ephysbudget.sim.subjects import subject_problems
    from ephysbudget.decode.observers import (alpha_gen, _SubjectData,
                                              _apply_inv, _quad)
    probs, means = subject_problems(model, pair, subjects[:2], "10-20")
    res = alpha_gen(probs, means, n_train=1)
    S = [_SubjectData(p, m) for p, m in zip(probs, means)]
    dl = [s.mu[1] - s.mu[0] for s in S]
    for i, j in ((0, 1), (1, 0)):
        w = _apply_inv(S[j], dl[j][:, None])[:, 0]
        pr = w @ dl[i]
        assert res["d2_zero_shot"][i] == pytest.approx(
            np.sign(pr) * pr ** 2 / _quad(S[i], w), rel=1e-6)
    full = alpha_gen(probs, means)
    assert full["zero_shot"] == pytest.approx(res["zero_shot"], rel=1e-12)


def test_lda_reaches_feature_ideal(model, pair):
    """With ample data, shrinkage LDA on window means reaches the
    feature-restricted ideal observer."""
    prob = model.problem("noise", pair, "10-20")
    d2f = fisher_features(prob, 2, model.grid)[0, 0]
    code = pair.with_(delta_rate=pair.params.delta_rate * np.sqrt(4 / d2f))
    lc = learning_curve(model, code, arr="10-20", stage="noise",
                        train_seconds=[4000], n_bins=2,
                        n_test_per_class=1500, seed=0)
    assert lc["d2_features"] == pytest.approx(4.0, rel=1e-6)
    assert lc["d2_features"] <= lc["d2_ceil"] * (1 + 1e-9)
    assert lc["eta_data"][0] == pytest.approx(1.0, abs=0.15)


def test_raudys_pikelis():
    assert raudys_pikelis(4.0, 10, 1e7) == pytest.approx(4.0, rel=1e-3)
    assert raudys_pikelis(4.0, 10, 20) < raudys_pikelis(4.0, 10, 200)
    assert np.isnan(raudys_pikelis(4.0, 100, 40))
