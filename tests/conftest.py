"""Shared fixtures: synthetic sphere head + toy kernels (fast, no
downloads). Real-kernel / fsaverage tests are marked slow."""
import numpy as np
import pytest

from ephysbudget import Params
from ephysbudget.sim.model import Model
from ephysbudget.sim import codes


@pytest.fixture(scope="session")
def params(tmp_path_factory):
    p = Params()
    p.sim.cache_dir = str(tmp_path_factory.mktemp("cache"))
    p.sim.n_dense_scalp = 300
    p.head.sphere_n_points = 2000
    return p


@pytest.fixture(scope="session")
def model(params):
    return Model.sphere(params)


@pytest.fixture(scope="session")
def model_wide(model):
    """Dip/bg observers see the whole cortex: the DPI holds exactly."""
    return model.with_(sim=dict(dip_margin_mm=1e4))


@pytest.fixture(scope="session")
def pair(model):
    return codes.patch_pair(model.anat, 10.0, 15.0, params=model.p.code)


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(0)
