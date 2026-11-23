"""Opt-in assistant-only fused CE for packed SFT.

The underlying pre-gradient/Triton CE kernel requires valid token IDs for all
rows. Select only supervised rows *before* the expensive vocabulary GEMM.
Autograd's index_select backward scatters gradients to original positions;
ignored rows therefore receive exactly zero language-model gradient.

This module deliberately does not alter the original CE kernel or model.
"""

import torch
import video_model_perf as perf


_unmasked_linear_ce = perf.linear_ce


def linear_ce_assistant_only(x, weight, targets, cap, chunk=1024, use_triton=False):
    if x.ndim != 2 or targets.ndim != 1 or x.shape[0] != targets.numel():
        raise ValueError("expected flattened hidden states and equally long targets")
    rows = torch.nonzero(targets.ne(-100), as_tuple=True)[0]
    # All-zero supervision is a data error, not a valid SFT step.
    if rows.numel() == 0:
        raise ValueError("SFT batch has zero supervised assistant tokens")
    selected_x = x.index_select(0, rows)
    selected_t = targets.index_select(0, rows)
    return _unmasked_linear_ce(selected_x, weight, selected_t, cap, chunk, use_triton)


def install():
    """Route Keyframe's dynamic `from video_model_perf import linear_ce` here."""
    perf.linear_ce = linear_ce_assistant_only
