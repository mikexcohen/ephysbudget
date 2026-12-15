"""ephysbudget: information budget of electrophysiological decoding.

See README.md. Typical use::

    from ephysbudget import Params
    from ephysbudget.sim.model import Model
    from ephysbudget.sim import codes
    from ephysbudget.decode.budget import budget
    m = Model(Params())                  # fsaverage, real kernels
    code = codes.patch_pair(m.anat, radius_mm=10, separation_mm=15)
    print(budget(m, code))               # d'^2, bits/s, αs in dB
"""
from .params import Params, describe, by_tag            # noqa: F401
from .framework import STAGES, FACTORS, TAGS, Budget    # noqa: F401
