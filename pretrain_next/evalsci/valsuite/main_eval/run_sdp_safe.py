# score_valsuite.py launcher: cuDNN SDPA has no engine for these shapes on B300 (torch in omni-tide venv); use flash/mem-efficient/math SDPA
import sys, runpy, torch
torch.backends.cuda.enable_cudnn_sdp(False)
sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")
