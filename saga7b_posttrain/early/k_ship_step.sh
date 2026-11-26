#!/bin/bash
# k_ship_step.sh STEP (2026-11-26: converts the KFAST2 full checkpoint step_STEP on CPU to the
# x24q file format (matrices float16, vectors fp32), exactly as k_gate_ship2.sh does, and ships it with its md5 to
# /workspace/k1eval_1125 for k_ck_eval.sh on pod K. Never touches the training files; low CPU / IO priority.
source /opt/saga_loop/code/env.sh
S=$1; F=$L/runs/kfast2/$(printf 'step_%07d.pt' $S); E=$L/runs/kfast2_eval; W=/workspace/k1eval_1125
[ -s $F ] || { echo "no $F"; exit 1; }
[ -s $E/kfast2_$S.f16.pt ] || CUDA_VISIBLE_DEVICES= nice -n 19 $PY_TRAIN - "$F" "$E/kfast2_$S.f16.pt" <<'PY'
import os, sys, torch
src, dst = sys.argv[1:]
sd = torch.load(src, map_location='cpu', mmap=True, weights_only=False)
m = {k: (v.detach().to(torch.float16) if v.is_floating_point() and v.dim() >= 2 else v.detach().clone()) for k, v in sd['model'].items()}
torch.save(dict(model=m, cfg=sd.get('cfg'), step=sd.get('step')), dst + '.tmp'); os.replace(dst + '.tmp', dst)
print('CONVERTED', dst, len(m))
PY
nice -n 19 ionice -c3 cp $E/kfast2_$S.f16.pt $W/kfast2_$S.pt.part && mv $W/kfast2_$S.pt.part $W/kfast2_$S.pt && sync $W/kfast2_$S.pt
md5sum $E/kfast2_$S.f16.pt | cut -c1-32 > $W/kfast2_$S.md5
echo "SHIPPED kfast2_$S"
