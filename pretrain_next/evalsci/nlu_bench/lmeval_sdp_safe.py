# lm-eval CLI with cuDNN SDPA disabled (no cuDNN SDPA engine for these shapes on B300 in the omni-tide torch build)
import sys, torch
torch.backends.cuda.enable_cudnn_sdp(False)
from lm_eval.__main__ import cli_evaluate
cli_evaluate()
