"""Run ZUNA's eeg_eval.py (argv: script, overrides...) with two patches.

1. CPU attention: on CPU, ZUNA calls flex_attention uncompiled, which uses
   a slow unfused path. Use SDPA with the dense block mask instead, as ZUNA
   itself does on Apple GPUs (MPS).
2. Electrode frame: ZUNA takes the positions of added channels from
   ``make_standard_montage(...).get_positions()``, in the montage's own
   frame, while recorded channels carry head-frame positions (MNE
   set_montage). For GSN-HydroCel-256 the two frames differ by ~2 cm, so
   return the montage already in the head frame.
"""
import runpy
import sys

import mne
import torch
import torch.nn.functional as F

_make = mne.channels.make_standard_montage


def _make_standard_montage(kind, *args, **kwargs):
    mont = _make(kind, *args, **kwargs)
    if kind != "GSN-HydroCel-256":
        return mont
    info = mne.create_info(mont.ch_names, 256.0, "eeg")
    info.set_montage(mont, verbose="ERROR")
    pos = {c["ch_name"]: c["loc"][:3].copy() for c in info["chs"]}
    return mne.channels.make_dig_montage(ch_pos=pos, coord_frame="head")


mne.channels.make_standard_montage = _make_standard_montage

import lingua.transformer as _lt  # noqa: E402  (on ZUNA's PYTHONPATH)


def _sdpa(xq, xk, xv, block_mask=None):
    attn_mask = None
    if block_mask is not None:
        q = torch.arange(xq.shape[2])
        kv = torch.arange(xk.shape[2])
        allowed = block_mask.mask_mod(0, 0, q[:, None], kv[None, :])
        attn_mask = allowed.to(xq.device)[None, None]
    return F.scaled_dot_product_attention(xq, xk, xv, attn_mask=attn_mask)


_lt.flex_attention = _sdpa

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
