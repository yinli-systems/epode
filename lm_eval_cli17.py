#!/usr/bin/env python3
"""lm-eval CLI with cuDNN scaled-dot-product attention disabled: on B300 (sm103) cuDNN has no valid engine for masked
attention ("No valid engine configs"), so every stock HF model in SDPA mode fails. Flash / mem-efficient / math remain.
usage: same arguments as `python -m lm_eval`"""
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
from lm_eval.__main__ import cli_evaluate

if __name__ == '__main__':
    cli_evaluate()
