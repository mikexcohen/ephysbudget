"""Slow tests: real LFPy kernels and the fsaverage head (downloads and
caches on first run). Run with:  python -m pytest -q tests -m slow"""
import pytest

from ephysbudget import Params

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def fs_model():
    from ephysbudget.sim.model import Model
    p = Params()
    p.sim.n_jobs = 8
    return Model(p)


def test_real_kernels(tmp_path):
    pytest.importorskip("lfpykernels")
    from ephysbudget.sim.kernels import TransferKernels
    p = Params()
    k = TransferKernels.compute(p.kernel)
    # E -> all: negative dipole (apical sinks), O(100) nA·µm per spike
    assert -1e3 < k.dipole["E"].min() < -50
    # laminar CSD profiles of E and I independent at every frequency
    c = k.csd_condition(1000.0, 1000)
    assert c[1:].min() > 1e-3


def test_fsaverage_budget(fs_model):
    from ephysbudget.sim import codes
    from ephysbudget.decode.budget import budget
    m = fs_model
    assert m.array("10-10").n_electrodes == 64
    assert m.array("10-20").n_electrodes == 19
    c = codes.patch_pair(m.anat, 10.0, 15.0, params=m.p.code)
    b = budget(m, c)
    d = [b.d2(s) for s in ("neur", "dip", "bg", "proj", "chan", "noise")]
    assert all(d[i + 1] <= d[i] * (1 + 1e-6) for i in range(len(d) - 1))
    assert b.d2("ceil") <= b.d2("body") * (1 + 1e-9)
    cal = m.brain.calib
    assert cal["shot_rms_uV"] < m.p.background.target_rms_uV
