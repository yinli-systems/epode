#!/bin/bash
# Diagnostic (2026-11-25 22:45 UTC): the step-2000 gate of KFAST2 shows GSM8K -9.3 and HumanEval -4.3 vs x24q (mid-run, LR 7e-5).
# The end of k_fast2.sh evaluates soup = 1/2 final + 1/2 x24q. This builds the same soup from the step-2000 gate copy now and ships
# it to pod K (k_soup_eval.sh there) to see whether the soup recovers GSM8K / HumanEval. CPU only; does not touch the training.
source /opt/saga_loop/code/env.sh
E=$L/runs/kfast2_eval; W=/workspace/k1eval_1125
CUDA_VISIBLE_DEVICES= nice -n 19 $PY_TRAIN - $E/kfast2_2000.f16.pt /opt/t18ev/final27/ckpt/x24q.f16.pt $E/soup2000.f16.pt <<'PY'
import os, sys, torch
a, b, o = sys.argv[1:]
A = torch.load(a, map_location='cpu', mmap=True, weights_only=False)['model']
X = torch.load(b, map_location='cpu', mmap=True, weights_only=False)
B = X['model']; miss = [k for k in A if k not in B]
m = {k: ((0.5 * v.float() + 0.5 * B[k].float()).to(v.dtype) if v.is_floating_point() and k in B else v.clone()) for k, v in A.items()}
torch.save(dict(model=m, cfg=X.get('cfg'), step='soup_kfast2_2000_half_x24q'), o + '.tmp'); os.replace(o + '.tmp', o)
print('SOUP2000', len(m), 'missing_in_x24q', miss[:5])
PY
[ -s $E/soup2000.f16.pt ] || { logmd "SOUP2000 failed"; exit 1; }
cp $E/soup2000.f16.pt $W/soup2000.pt.part && mv $W/soup2000.pt.part $W/soup2000.pt && sync $W/soup2000.pt
md5sum $E/soup2000.f16.pt | cut -c1-32 > $W/soup2000.md5
logmd "SOUP2000 (1/2 KFAST2 step 2000 + 1/2 x24q) shipped to /workspace/k1eval_1125 for a gate check on pod K"
