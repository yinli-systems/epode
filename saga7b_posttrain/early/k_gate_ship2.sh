#!/bin/bash
# Gate shipping for the KFAST2 run (steps 1000-4000; the final is judged on M by k_fast2.sh) (2026-11-25): each saved checkpoint (1000, 2000, ... and the last) is converted on CPU to the
# x24q file format (matrices float16, vectors fp32, keys model/cfg/step), written locally under runs/kfast_eval and copied to
# /workspace/k1eval_1125 with its md5 for the gate evaluation on pod K (k_gate_eval.sh). Never touches the training files.
source /opt/saga_loop/code/env.sh
OUT=$L/runs/kfast2; E=$L/runs/kfast2_eval; W=/workspace/k1eval_1125; STEPS=${STEPS:-5000}; mkdir -p $E
for S in 1000 2000 3000 4000; do
  F=$OUT/$(printf 'step_%07d.pt' $S)
  until [ -s $F ] && [ ! -e $F.tmp ]; do sleep 60; done; sleep 30
  CUDA_VISIBLE_DEVICES= nice -n 19 $PY_TRAIN - "$F" "$E/kfast2_$S.f16.pt" <<'PY'
import sys, torch
src, dst = sys.argv[1:]
sd = torch.load(src, map_location='cpu', mmap=True, weights_only=False)
m = {k: (v.detach().to(torch.float16) if v.is_floating_point() and v.dim() >= 2 else v.detach().clone()) for k, v in sd['model'].items()}
torch.save(dict(model=m, cfg=sd.get('cfg'), step=sd.get('step')), dst + '.tmp'); import os; os.replace(dst + '.tmp', dst)
print('CONVERTED', dst, len(m))
PY
  nice -n 19 ionice -c3 cp $E/kfast2_$S.f16.pt $W/kfast2_$S.pt.part && mv $W/kfast2_$S.pt.part $W/kfast2_$S.pt
  md5sum $E/kfast2_$S.f16.pt | cut -c1-32 > $W/kfast2_$S.md5
  echo "SHIP_KFAST2_$S" >> $W/kfast2_ship.log; logmd "KFAST2 gate checkpoint $S shipped to pod K"
done
