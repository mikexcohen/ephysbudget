"""EEG "super-resolution": inferring unrecorded channels.   [H1, α_chan]

Can a model that predicts a dense montage from a sparse one recover the
information the sparse montage missed? By the data-processing inequality, no:
any function of the recorded channels carries at most their information about
the code. This module lets the figures test it with a real model, ZUNA1.1
(Zyphra; 380M-parameter diffusion autoencoder, `pip install zuna`), which
infers EEG at arbitrary scalp positions from the recorded ones.

* ``continuous_recording``: one continuous recording with one event per
  ``epoch_s`` (alternative ``labels[i]``, the mean response of
  ``Model.sample`` from the epoch start) and Gaussian noise with the model's
  spectra and covariances, generated over the whole recording so there are no
  seams between events (ZUNA expects continuous EEG). Channels in µV,
  average reference.
* ``zuna_upsample``: run ZUNA on recordings of a subset of the GSN-256
  channels and infer the others at their GSN-HydroCel-256 positions.

ZUNA only sees the measured channels: the others are added by name, so their
true data never enter the average reference or the normalization. ZUNA scales
each added channel by the standard deviation of its (zero) input after the
average reference, i.e. of the reference signal, plus its 1e-6 V guard;
``zuna_upsample`` rescales the inferred channels to the measured channels'
standard deviation, as for a recorded channel (needed only for amplitudes,
not for information).

Speed (CPU, 12 threads): attention cost grows with the square of the tokens
per segment (channels x 8 per second), so segments are short (default 1 s;
ZUNA accepts 0.5-30 s) and each batch holds one segment.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ZUNA_FS = 256.0          # ZUNA's sampling rate (Hz)
ZUNA_TOKEN = 32          # samples per token


def continuous_recording(model, code, arr, labels, fs=ZUNA_FS, seed=0):
    """(n_channels, n_events * fs * epoch) µV, one event per model epoch
    (model.grid: n_t / fs_model seconds), stage 'noise'."""
    from scipy.signal import resample
    g = model.grid
    prob = model.problem("noise", code, arr)
    B = np.eye(prob.array.d) if prob.basis is None else prob.basis
    terms = model.sensor_terms(code, prob.array, contrasts=False, body=False)
    mu_f = sum(np.einsum("da,f->adf", B.T @ G, s * g.band) for G, s in terms)
    epoch_s = g.n_t / g.fs
    n_ep = int(round(epoch_s * fs))
    mu = resample(np.fft.irfft(mu_f, n=g.n_t, axis=-1), n_ep, axis=-1)
    labels = np.asarray(labels)
    N = len(labels) * n_ep
    f = np.fft.rfftfreq(N, 1.0 / fs)
    lo, hi = g.band_hz
    band = (f >= lo) & (f <= (fs / 2 if hi is None else hi))
    real = np.zeros(len(f), bool)
    real[0] = True
    if N % 2 == 0:
        real[-1] = True
    rng = np.random.default_rng(seed)
    x = np.zeros((prob.noise.d, N))
    for c in prob.noise.comps:
        lam, V = np.linalg.eigh(0.5 * (c.C + c.C.T))
        keep = lam > lam.max() * 1e-12
        S = V[:, keep] * np.sqrt(lam[keep])
        # same per-Hz density as Model.sample (psd scales with fs / bin)
        psd = np.interp(f, g.f, c.psd) * fs / g.fs
        amp = np.sqrt(N * np.maximum(psd, 0)) * band
        xi = (rng.standard_normal((S.shape[1], len(f)))
              + 1j * rng.standard_normal((S.shape[1], len(f)))) / np.sqrt(2)
        xi[:, real] = rng.standard_normal((S.shape[1], real.sum()))
        x += S @ np.fft.irfft(xi * amp, n=N, axis=-1)
    x = x.reshape(-1, len(labels), n_ep)
    x += mu[labels].transpose(1, 0, 2)
    return prob.array.to_channels(B @ x.reshape(-1, N))


def zuna_upsample(recordings, ch_names, measured, work_dir, fs=ZUNA_FS,
                  sample_steps=50, segment_sec=1.0, highpass_hz=0.5,
                  threads=None):
    """Infer the channels not in ``measured`` from those in it.

    recordings: list of (len(ch_names), T) arrays (µV); ch_names: GSN-256
    names; measured: the names ZUNA sees. Returns a list of
    (len(ch_names), T) arrays in ch_names order (µV): the measured channels
    as ZUNA saw them (high-pass filtered), the others inferred."""
    import mne
    work_dir = Path(work_dir)
    in_dir, out_dir = work_dir / "in", work_dir / "out"
    for d in (in_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)
    ch_names = list(ch_names)
    meas = [ch_names.index(n) for n in measured]
    added = [n for n in ch_names if n not in set(measured)]
    mont = mne.channels.make_standard_montage("GSN-HydroCel-256")
    for i, V in enumerate(recordings):
        info = mne.create_info(list(measured), fs, "eeg")
        raw = mne.io.RawArray(V[meas] * 1e-6, info, verbose="ERROR")
        raw.set_montage(mont, on_missing="raise", verbose="ERROR")
        raw.save(in_dir / f"rec{i:04d}_raw.fif", overwrite=True,
                 verbose="ERROR")
    tokens = len(ch_names) * int(round(segment_sec * fs)) // ZUNA_TOKEN
    _run_zuna(in_dir, out_dir, work_dir / "tmp", added, segment_sec,
              highpass_hz, sample_steps, tokens, threads)
    seg = int(round(segment_sec * fs)) // ZUNA_TOKEN * ZUNA_TOKEN
    out = []
    for i, V in enumerate(recordings):
        raw = mne.io.read_raw_fif(out_dir / "hybrid" / f"rec{i:04d}_raw.fif",
                                  preload=True, verbose="ERROR")
        Y = raw.get_data(picks=ch_names) * 1e6           # (n_ch, T') µV
        is_add = np.isin(ch_names, added)
        ref = Y[~is_add].mean(0)                         # ZUNA's avg-ref offset
        for s0 in range(0, Y.shape[1], seg):
            sl = slice(s0, s0 + seg)
            sd_ref = ref[sl].std() + 1.0                 # ZUNA's scale: SD + 1e-6 V
            sd_meas = np.sqrt(((Y[~is_add, sl] - ref[sl]) ** 2).mean(1)
                              .mean())                   # rms channel SD
            Y[is_add, sl] = ref[sl] + (Y[is_add, sl] - ref[sl]
                                       + ref[sl].mean()) * sd_meas / sd_ref
        T = min(V.shape[1], Y.shape[1])
        out.append(np.pad(Y[:, :T], ((0, 0), (0, V.shape[1] - T))))
    return out


def _run_zuna(in_dir, out_dir, tmp_dir, added, segment_sec, highpass_hz,
              sample_steps, tokens_per_batch, threads=None):
    """zuna.reconstruct_fif, but on CPU, with the GSN-256 montage (head
    frame) as the source of the added channels' positions, and SDPA
    attention (see _zuna_launch.py)."""
    import zuna
    app = Path(zuna.__file__).parent / \
        "inference/AY2l/lingua/apps/AY2latent_bci"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ov = {
        "config": app / "configs/config_infer_fif.yaml",
        "dump_dir": tmp_dir.absolute(),
        "inference_figures_dir": tmp_dir.absolute(),
        "data.data_dir": Path(in_dir).absolute(),
        "data.v4_recon_save_fif": "true",
        "data.v4_recon_out_dir": Path(out_dir).absolute(),
        "data.v4_segment_sec": segment_sec,
        "data.v4_highpass_hz": highpass_hz,
        "data.v4_use_fif_annotations": "false",
        "data.v4_recon_annotate_infill": "false",
        "data.v4_upsample_montage": "GSN-HydroCel-256",
        "data.v4_target_channel_count": "[" + ",".join(added) + "]",
        "diffusion_cfg": 1.0,
        "diffusion_sample_steps": sample_steps,
        "data.target_packed_seqlen": tokens_per_batch,
    }
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["WANDB_MODE"] = "disabled"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(app.parent.parent), str(app), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    for k in [k for k in env if k.startswith("SLURM_")]:
        del env[k]
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)
    launch = Path(__file__).with_name("_zuna_launch.py")
    subprocess.run([sys.executable, str(launch), str(app / "eeg_eval.py")]
                   + [f"{k}={v}" for k, v in ov.items()], env=env, check=True)
