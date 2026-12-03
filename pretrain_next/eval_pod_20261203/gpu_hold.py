#!/usr/bin/env python3
"""gpu_hold.py PARENT_PID [GIB].

Holds GIB of memory on the visible GPU for as long as PARENT_PID (our eval worker) lives. Why: the other project on this pod (/opt/sc
model-ladder scheduler) starts a job on any GPU that holds < 1 GiB. Our eval process needs ~15 s to import and load the model, and there is
a gap between units, so without a hold it could land a vLLM job on a GPU our worker has claimed and one of the two would run out of memory.
With the hold the claimed GPU never looks free to it; its running jobs are never touched. The worker kills this process (exact PID) when done.
"""
import os, sys, time
import torch

pid = int(sys.argv[1]); gib = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
x = torch.zeros(int(gib * (1 << 30)), dtype=torch.uint8, device="cuda")   # zeros = memory really committed
torch.cuda.synchronize()
print(f"{time.strftime('%H:%M:%S', time.gmtime())} HOLD {gib} GiB on CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
      f"pid {os.getpid()} for worker {pid}", flush=True)
while True:
    try:
        os.kill(pid, 0)
    except OSError:
        break
    time.sleep(2)
