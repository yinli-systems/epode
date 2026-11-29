"""DECISION (b): run the unchanged epic15a19 proxy trainer (train_text13_arch.py) on uint32 reels (vocab > 65536)."""
import runpy, sys, numpy as np
import kf12_reels_next as RN
RN.DTYPE, RN.EXT = np.uint32, 'u32'
T = '/opt/pretrain_next/epic15a19_20261129/code/train_text13_arch.py'
sys.argv = [T] + sys.argv[1:]
runpy.run_path(T, run_name='__main__')
