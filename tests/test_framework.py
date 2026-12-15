"""Information conversions, parameters, framework names."""
import numpy as np
import pytest

from ephysbudget import Params, describe
from ephysbudget.framework import FACTORS, STAGES, pairwise_from_gram
from ephysbudget.params import iter_params, label
from ephysbudget.decode import information as inf


def test_bits_limits():
    assert inf.bits_binary(0.0) == pytest.approx(0.0, abs=1e-12)
    assert inf.bits_binary(400.0) == pytest.approx(1.0, abs=1e-6)
    b = inf.bits_binary(np.array([0.1, 1, 4, 16]))
    assert np.all(np.diff(b) > 0) and np.all((b > 0) & (b < 1))
    # small-d' limit: I ≈ d'^2 / (8 ln 2)
    assert inf.bits_binary(1e-3) == pytest.approx(1e-3 / (8 * np.log(2)),
                                                  rel=1e-2)
    assert inf.d2_from_bits_binary(inf.bits_binary(2.0)) == \
        pytest.approx(2.0, rel=1e-6)


def test_bits_binary_matches_monte_carlo():
    for d2 in (0.5, 3.0):
        assert inf.bits_multiclass(np.array([[d2]]), n_mc=200000) == \
            pytest.approx(inf.bits_binary(d2), abs=5e-3)


def test_bits_latent():
    F = np.diag([3.0, 0.0])
    assert inf.bits_latent(F) == pytest.approx(0.5 * np.log2(4.0))


def test_conversions():
    d = np.array([0.5, 1.0, 2.0])
    assert np.allclose(inf.d_from_accuracy(inf.accuracy_from_d(d)), d)
    assert np.allclose(inf.d_from_auc(inf.auc_from_d(d)), d)
    assert inf.data_needed(1.0, 0.25) == pytest.approx(4.0)


def test_pairwise_from_gram():
    G = np.array([[4.0, 1.0], [1.0, 9.0]])
    P = pairwise_from_gram(G)
    assert P[0, 1] == 4 and P[0, 2] == 9 and P[1, 2] == 4 + 9 - 2
    assert np.allclose(np.diag(P), 0)


def test_every_parameter_tagged():
    p = Params()
    rows = list(iter_params(p))
    assert len(rows) > 50
    for g, n, v, tag, fac, unit, doc in rows:
        assert tag and fac and doc, (g, n)
    describe(p)
    assert "[CODE" in label(p, "code", "delta_rate")


def test_framework_names():
    assert STAGES[0] == "neur" and STAGES[-1] == "ceil"
    for f in FACTORS.values():
        if f.num:
            assert f.num in STAGES and f.den in STAGES
