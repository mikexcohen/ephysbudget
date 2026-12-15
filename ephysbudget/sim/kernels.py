"""Spike -> transmembrane-current transfer kernels via LFPykernels.   [H1]

The kernel method (Hagen et al. 2022, PLoS Comput Biol 18:e1010353) gives,
for each presynaptic population X, the response of *all* postsynaptic cells
to ONE spike of ONE neuron in X (synaptic plus return currents, linearized
around Vrest, averaged over synapse placements and delays). Two probes of
the same kernels are kept:

* ``dipole[X]`` (n_lag,): current dipole moment along the cell axis
  (nA·µm per spike; +z = soma -> apical = outward cortical normal);
* ``csd[X]`` (n_z, n_lag): laminar CSD in cylinders of the population
  radius (nA/µm^3 per spike), depth bins ``z_edges`` (µm, rel. to the mean
  soma depth).

A population rate a_X(t) (spikes per bin per vertex) produces
dipole(t) = Σ_X (p_X * a_X)(t). Physically EEG sees the synaptic input that
spikes deliver, so whether a code recruits I cells (whose perisomatic
synapses give large dipoles) is a CODE assumption.

**Dip-level equivalence.** With n_pop populations, every CSD at a vertex lies
in span{H_X(f)} at each frequency. If those n_pop depth profiles are linearly
independent (``csd_condition``), observing the laminar CSD is exactly
equivalent to observing the population spike counts per vertex, so the
kernels drop out of the dip-level observer; they first enter at α_proj.

Default network: the E/I ball-and-stick example network of LFPykernels.
Morphology and mechanism files are downloaded from its GitHub repository at
first use (GPL-3; not copied into this repository).

Units: LFPykernels works in µm, ms, nA. ``dipole_fir`` converts to nAm.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import urllib.request
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from ..params import repo_path

import numpy as np
import scipy.stats as st

# Files are fetched from the main branch, so a future change upstream could
# change the kernels; the decbudget paper used the files of December 2026
# (cached kernels are keyed by KernelParams only, not by these files).
RAW_URL = "https://raw.githubusercontent.com/LFPy/LFPykernels/main/examples/"
MODEL_FILES = ["BallAndSticksTemplate.hoc", "BallAndSticks_E.hoc",
               "BallAndSticks_I.hoc", "mod/exp2synI.mod",
               "mod/NaTa_t_frozen.mod", "mod/SKv3_1_frozen.mod",
               "mod/Ih_linearized_v2_frozen.mod"]


# ---------------------------------------------------------------------------
def default_network():
    """E/I ball-and-stick network of the LFPykernels examples
    (examples/example_network_parameters.py; Hagen et al. 2022). Nested
    lists are [pre][post], populations ordered as in ``populations``."""
    return dict(
        populations=["E", "I"],
        sizes=[8192, 1024],
        morphologies=["BallAndSticks_E.hoc", "BallAndSticks_I.hoc"],
        radius_um=150.0,          # population cylinder radius
        loc_um=0.0,               # mean soma depth
        scale_um=75.0,            # SD of soma depth
        conn_prob=[[0.05, 0.05], [0.05, 0.05]],
        weights=[[0.00015, 0.00012], [0.0045, 0.0020]],   # µS
        synapse=[[dict(tau1=0.2, tau2=1.8, e=0.0),
                  dict(tau1=0.2, tau2=1.8, e=0.0)],
                 [dict(tau1=0.1, tau2=9.0, e=-80.0),
                  dict(tau1=0.1, tau2=9.0, e=-80.0)]],
        delay=[[dict(a=(0.3 - 1.5) / 0.3, b=np.inf, loc=1.5, scale=0.3),
                dict(a=(0.3 - 1.4) / 0.4, b=np.inf, loc=1.4, scale=0.4)],
               [dict(a=(0.3 - 1.4) / 0.5, b=np.inf, loc=1.3, scale=0.5),
                dict(a=(0.3 - 1.2) / 0.6, b=np.inf, loc=1.2, scale=0.6)]],
        multapse=[[dict(a=(1 - 2.) / .4, b=(10 - 2.) / .4, loc=2., scale=.4),
                   dict(a=(1 - 2.) / .6, b=(10 - 2.) / .6, loc=2., scale=.6)],
                  [dict(a=(1 - 5.) / .9, b=(10 - 5.) / .9, loc=5., scale=.9),
                   dict(a=(1 - 5.) / 1.1, b=(10 - 5.) / 1.1, loc=5.,
                        scale=1.1)]],
        syn_pos=[[dict(section=["apic", "dend"], fun=["norm", "norm"],
                       funargs=[dict(loc=0., scale=100.),
                                dict(loc=500., scale=100.)],
                       funweights=[0.5, 1.]),
                  dict(section=["apic", "dend"], fun=["norm"],
                       funargs=[dict(loc=50., scale=100.)], funweights=[1.])],
                 [dict(section=["soma", "apic", "dend"], fun=["norm"],
                       funargs=[dict(loc=-50., scale=100.)], funweights=[1.]),
                  dict(section=["soma", "apic", "dend"], fun=["norm"],
                       funargs=[dict(loc=-100., scale=100.)],
                       funweights=[1.])]],
        ext_synapse=dict(syntype="Exp2Syn", weight=0.0002, tau1=0.2,
                         tau2=1.8, e=0.0),
        nu_ext=40.0,
        n_ext=[450, 160],
        g_pas=0.0003,
    )


def fetch_model_files(model_dir):
    model_dir = repo_path(model_dir)
    (model_dir / "mod").mkdir(parents=True, exist_ok=True)
    for f in MODEL_FILES:
        dest = model_dir / f
        if not dest.exists():
            urllib.request.urlretrieve(RAW_URL + f, dest)
    return model_dir


def load_mechanisms(model_dir):
    import neuron
    mod_dir = repo_path(model_dir) / "mod"
    if neuron.load_mechanisms(str(mod_dir), warn_if_already_loaded=False):
        return True
    res = subprocess.run(["nrnivmodl"], cwd=mod_dir, capture_output=True,
                         text=True)
    if res.returncode != 0:
        raise RuntimeError("nrnivmodl failed:\n" + res.stdout + res.stderr)
    return neuron.load_mechanisms(str(mod_dir))


# ---------------------------------------------------------------------------
class TransferKernels:
    """Per-spike dipole and laminar-CSD kernels per presynaptic population.

    dipole[X] (n_lag,) nA·µm; csd[X] (n_z, n_lag) nA/µm^3; lags are
    (1..n_lag)*dt_ms (causal FIR). density[X]: neurons per mm^2 of cortex.
    rate[X]: baseline rates (spikes/s) the kernels were linearized at, also
    used for shot noise.
    """

    def __init__(self, dipole, csd, z_edges, dt_ms, density, rate,
                 meta=None):
        self.dipole = {k: np.asarray(v, float) for k, v in dipole.items()}
        self.csd = {k: np.asarray(v, float) for k, v in csd.items()}
        self.z_edges = np.asarray(z_edges, float)
        self.dt_ms = float(dt_ms)
        self.density = dict(density)
        self.rate = dict(rate)
        self.meta = dict(meta or {})

    @property
    def populations(self):
        return list(self.dipole)

    @property
    def n_pop(self):
        return len(self.dipole)

    # ----------------------------------------------------------- resample
    def _fir(self, h, fs):
        """Bin-averaged causal FIR on the simulation grid (per spike).

        Spikes are counted in bins [j/fs, (j+1)/fs) and the signal sampled at
        k/fs. A spike at a uniform time within bin j contributes on average
        fs * ∫_{(l-1)/fs}^{l/fs} H(τ) dτ at lag l = k - j, so h[0] = 0."""
        h = np.atleast_2d(h)
        dt, step = self.dt_ms, 1000.0 / fs
        lags = np.arange(1, h.shape[-1] + 1) * dt
        n_out = int(np.ceil(lags[-1] / step)) + 1
        out = np.zeros(h.shape[:-1] + (n_out,))
        ell = np.ceil(lags / step - 1e-9).astype(int)
        for i in range(h.shape[0]):
            np.add.at(out[i], ell, h[i] * dt)
        return out / step

    def dipole_fir(self, fs):
        """{X: (n_lag,)} dipole per spike on the fs grid, nAm."""
        return {X: self._fir(h, fs)[0] * 1e-6 for X, h in self.dipole.items()}

    def csd_fir(self, fs):
        """{X: (n_z, n_lag)} CSD per spike on the fs grid, nA/µm^3."""
        return {X: self._fir(h, fs) for X, h in self.csd.items()}

    def dipole_tf(self, fs, n_t):
        """(n_pop, F) rfft of the dipole FIRs, nAm per spike (circular,
        n_t samples)."""
        firs = self.dipole_fir(fs)
        out = np.zeros((self.n_pop, n_t // 2 + 1), complex)
        for i, X in enumerate(self.populations):
            h = firs[X]
            if len(h) > n_t:
                raise ValueError("kernel longer than the event window")
            out[i] = np.fft.rfft(h, n=n_t)
        return out

    def csd_tf(self, fs, n_t):
        """(n_pop, n_z, F) rfft of the CSD FIRs."""
        firs = self.csd_fir(fs)
        return np.stack([np.fft.rfft(firs[X], n=n_t, axis=-1)
                         for X in self.populations])

    @property
    def radius_um(self):
        """Population cylinder radius: the lateral spread of one spike's
        postsynaptic currents."""
        return float(self.meta.get("radius_um", 150.0))

    @property
    def z_centers_um(self):
        return 0.5 * (self.z_edges[:-1] + self.z_edges[1:])

    def current_tf(self, fs, n_t):
        """(n_pop, n_z, F) transmembrane current per depth bin per spike
        (nA): CSD x cylinder volume, rfft on the fs grid. Current
        conservation is enforced (the net current, < 1 % of the total when
        the bins cover the cells, is spread evenly over the bins), so the
        profiles have no monopole."""
        vol = np.pi * self.radius_um ** 2 * np.diff(self.z_edges)  # µm^3
        I = self.csd_tf(fs, n_t) * vol[None, :, None]
        return I - I.mean(1, keepdims=True)

    def csd_condition(self, fs, n_t, band_mask=None):
        """Per-frequency ratio of smallest to largest singular value of the
        (n_z x n_pop) CSD transfer matrix. Values >> 1e-8 mean the laminar
        CSD determines the population counts exactly (dip-level
        equivalence, see module doc)."""
        H = self.csd_tf(fs, n_t)                    # (P, Z, F)
        s = np.linalg.svd(np.moveaxis(H, -1, 0), compute_uv=False)
        r = s[:, -1] / np.maximum(s[:, 0], 1e-300)
        return r if band_mask is None else r[band_mask]

    # ------------------------------------------------------------ compute
    @classmethod
    def compute(cls, kp):
        """Run LFPykernels for every (post Y, pre X) pair with dipole and
        laminar CSD probes; sum over Y."""
        import neuron  # noqa: F401  (import before LFPy)
        from lfpykernels import KernelApprox, KernelApproxCurrentDipoleMoment
        net = default_network()
        net.update(deepcopy(kp.network_overrides))
        model_dir = fetch_model_files(kp.model_dir)
        load_mechanisms(model_dir)
        pops, sizes = net["populations"], net["sizes"]
        rates = {p: kp.baseline_rate[p] for p in pops}
        biophys = _biophys_functions(kp.biophys, net["g_pas"])
        z0, z1, dz = kp.csd_edges_um
        edges = np.arange(z0, z1 + dz / 2, dz) + net["loc_um"]
        z = np.c_[edges[:-1], edges[1:]]
        r = np.full(len(z), net["radius_um"])

        cwd = os.getcwd()
        os.chdir(model_dir)
        try:
            dip = {X: 0.0 for X in pops}
            csd = {X: 0.0 for X in pops}
            for i, X in enumerate(pops):
                for j, Y in enumerate(pops):
                    cellParameters = dict(
                        templatefile="BallAndSticksTemplate.hoc",
                        templatename="BallAndSticksTemplate",
                        templateargs=None, delete_sections=False,
                        morphology=net["morphologies"][j],
                        custom_fun=biophys,
                        custom_fun_args=[dict(Vrest=kp.Vrest)] * len(biophys))
                    synapseParameters = [
                        dict(weight=net["weights"][ii][j], syntype="Exp2Syn",
                             **net["synapse"][ii][j])
                        for ii in range(len(pops))]
                    synpos = []
                    for ii in range(len(pops)):
                        d = deepcopy(net["syn_pos"][ii][j])
                        d["fun"] = [getattr(st, f) for f in d["fun"]]
                        synpos.append(d)
                    kernel = KernelApprox(
                        X=pops, Y=Y, N_X=np.array(sizes), N_Y=sizes[j],
                        C_YX=np.array([net["conn_prob"][ii][j]
                                       for ii in range(len(pops))]),
                        cellParameters=cellParameters,
                        populationParameters=dict(radius=net["radius_um"],
                                                  loc=net["loc_um"],
                                                  scale=net["scale_um"]),
                        multapseFunction=st.truncnorm,
                        multapseParameters=[net["multapse"][ii][j]
                                            for ii in range(len(pops))],
                        delayFunction=st.truncnorm,
                        delayParameters=[net["delay"][ii][j]
                                         for ii in range(len(pops))],
                        synapseParameters=synapseParameters,
                        synapsePositionArguments=synpos,
                        extSynapseParameters=net["ext_synapse"],
                        nu_ext=net["nu_ext"], n_ext=net["n_ext"][j],
                        nu_X=rates)
                    probes = [KernelApproxCurrentDipoleMoment(cell=None),
                              _LaminarCSD(z=z, r=r)]
                    out = kernel.get_kernel(probes=probes, Vrest=kp.Vrest,
                                            dt=kp.dt_ms, X=X, t_X=200.0,
                                            tau=kp.tau_ms, g_eff=kp.g_eff,
                                            fir=True)
                    dip[X] = dip[X] + out["KernelApproxCurrentDipoleMoment"][2]
                    csd[X] = csd[X] + out["LaminarCurrentSourceDensity"]
        finally:
            os.chdir(cwd)
        area_mm2 = np.pi * (net["radius_um"] * 1e-3) ** 2
        density = {X: n / area_mm2 for X, n in zip(pops, sizes)}
        meta = dict(biophys=kp.biophys, g_eff=kp.g_eff, Vrest=kp.Vrest,
                    radius_um=net["radius_um"])
        return cls(dip, csd, edges, kp.dt_ms, density, rates, meta)

    @classmethod
    def load_or_compute(cls, kp, cache_dir="cache"):
        d = asdict(kp)
        d.pop("model_dir")
        key = hashlib.md5(json.dumps(d, sort_keys=True, default=str)
                          .encode()).hexdigest()[:10]
        fname = repo_path(cache_dir) / f"kernels_{key}.npz"
        if fname.exists():
            return cls.load(fname)
        k = cls.compute(kp)
        repo_path(cache_dir).mkdir(parents=True, exist_ok=True)
        k.save(fname)
        return k

    @classmethod
    def toy(cls, dt_ms=2 ** -4, tau_ms=50.0, rate=None):
        """Analytic stand-in kernels with roughly LFPy-like amplitudes.
        FOR TESTS ONLY, never for scientific results."""
        t = np.arange(1, int(tau_ms / dt_ms) + 1) * dt_ms
        gE = np.exp(-t / 4.0) - np.exp(-t / 0.5)
        gI = np.exp(-t / 9.0) - np.exp(-t / 0.5)
        edges = np.arange(-300.0, 1001.0, 100.0)
        zc = 0.5 * (edges[:-1] + edges[1:])
        # E: apical sink / basal source; I: perisomatic source pattern
        prof_E = -np.exp(-0.5 * ((zc - 500) / 100) ** 2) \
            + 0.6 * np.exp(-0.5 * (zc / 100) ** 2)
        prof_I = np.exp(-0.5 * (zc / 80) ** 2) \
            - 0.5 * np.exp(-0.5 * ((zc - 250) / 150) ** 2)
        dip = {"E": -260.0 * gE, "I": 2000.0 * gI}
        csd = {"E": 1e-6 * np.outer(prof_E, gE),
               "I": 1e-5 * np.outer(prof_I, gI)}
        rate = rate or dict(E=2.3, I=4.9)
        return cls(dip, csd, edges, dt_ms, {"E": 1.16e5, "I": 1.45e4}, rate,
                   dict(toy=True, radius_um=150.0))

    # ------------------------------------------------------------------ io
    def save(self, path):
        np.savez(path, dt_ms=self.dt_ms, z_edges=self.z_edges,
                 dipole=json.dumps({k: v.tolist()
                                    for k, v in self.dipole.items()}),
                 csd=json.dumps({k: v.tolist() for k, v in self.csd.items()}),
                 density=json.dumps(self.density),
                 rate=json.dumps(self.rate), meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        return cls(json.loads(str(d["dipole"])), json.loads(str(d["csd"])),
                   d["z_edges"], float(d["dt_ms"]),
                   json.loads(str(d["density"])), json.loads(str(d["rate"])),
                   json.loads(str(d["meta"])))

    def summary(self):
        lines = ["TransferKernels (" + ", ".join(
            f"{k}={v}" for k, v in self.meta.items()) + ")"]
        for X, h in self.dipole.items():
            lines.append(
                f"  pre {X}: dipole peak {h[np.argmax(abs(h))]:.3g} nA·µm, "
                f"integral {h.sum() * self.dt_ms:.3g} nA·µm·ms per spike; "
                f"{self.density[X]:.3g} neurons/mm^2 at "
                f"{self.rate[X]} spikes/s")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
def _LaminarCSD(z, r):
    """lfpykit.LaminarCurrentSourceDensity built with cell=None, as
    LFPykernels probes must be (its constructor otherwise reads cell.length
    for a resolution warning; get_kernel attaches the cell later)."""
    from lfpykit import LaminarCurrentSourceDensity

    class LaminarCurrentSourceDensity_(LaminarCurrentSourceDensity):
        def __init__(self, z, r):
            self.cell = None
            self.z = np.asarray(z, float)
            self.r = np.asarray(r, float)
            self.lateral_offset = np.array([0., 0.])

    probe = LaminarCurrentSourceDensity_(z, r)
    probe.__class__.__name__ = "LaminarCurrentSourceDensity"
    return probe


def _biophys_functions(kind, g_pas):
    """Membrane setup for LFPy.TemplateCell (custom_fun)."""

    def set_passive(cell, Vrest):
        for sec in cell.template.all:
            sec.insert("pas")
            sec.g_pas = g_pas
            sec.e_pas = Vrest

    def set_frozen_hay2011(cell, Vrest):
        # passive-frozen Hay et al. 2011 channels (LFPykernels examples)
        for sec in cell.template.all:
            sec.insert("pas")
            sec.insert("NaTa_t_frozen")
            sec.insert("SKv3_1_frozen")
            sec.insert("Ih_linearized_v2_frozen")
            sec.e_pas = Vrest
            sec.V_R_NaTa_t_frozen = Vrest
            sec.V_R_SKv3_1_frozen = Vrest
            sec.V_R_Ih_linearized_v2_frozen = Vrest
            sec.ena = Vrest
            sec.ek = Vrest
            if sec.name().rfind("soma") >= 0:
                sec.gNaTa_tbar_NaTa_t_frozen = 2.04
                sec.gSKv3_1bar_SKv3_1_frozen = 0.693
                sec.g_pas = 0.0000338
                sec.gIhbar_Ih_linearized_v2_frozen = 0.0002
            else:
                sec.gNaTa_tbar_NaTa_t_frozen = 0.0213
                sec.gSKv3_1bar_SKv3_1_frozen = 0.000261
                sec.g_pas = 0.0000589
                sec.gIhbar_Ih_linearized_v2_frozen = 0.0002 * 10

    def make_cell_uniform(cell, Vrest):
        import neuron
        neuron.h.t = 0
        neuron.h.finitialize(Vrest)
        neuron.h.fcurrent()
        for sec in cell.allseclist:
            for seg in sec:
                seg.e_pas = seg.v
                if neuron.h.ismembrane("na_ion", sec=sec):
                    seg.e_pas += seg.ina / seg.g_pas
                if neuron.h.ismembrane("k_ion", sec=sec):
                    seg.e_pas += seg.ik / seg.g_pas

    if kind == "passive":
        return [set_passive]
    if kind == "frozen":
        return [set_frozen_hay2011, make_cell_uniform]
    raise ValueError(f"unknown biophys {kind!r}")
