#!/bin/bash
# Eval pod, 2026-11-14: smoke test of the round-2 fused port (repo 902e4c5, md5 f1fd0d34) now in hf17/modeling_epode.py.
# Scores the step-28,000 two-worker mean on ARC-Challenge and PIQA (every item, same specs as evalpod_avg8.sh) and prints
# them next to the scores the same checkpoint got with the ac18b38 file (48.46 / 76.06). Holds /opt/t18/gpu.lock and
# waits while a checkpoint of ours is pending, like the other GPU jobs. Result: /opt/t18/fused2_smoke/res.txt
R=/opt/keyframe-v12-20261106; O=/opt/t18/fused2_smoke; mkdir -p $O; cd $R || exit 1; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
G=$($PY -c "
import torch
x = torch.randn(64, 256, device='cuda', dtype=torch.bfloat16); w = torch.randn(4, 256, 128, device='cuda', dtype=torch.bfloat16)
offs = torch.tensor([10, 30, 30, 64], device='cuda', dtype=torch.int32)
try:
    y = torch._grouped_mm(x, w, offs=offs); ref = torch.cat([x[:10] @ w[0], x[10:30] @ w[1], x[30:64] @ w[3]])
    print(1 if (y.float() - ref.float()).abs().max().item() < 0.5 else 0)
except Exception as e: print(0)" 2>/dev/null | tail -1)
export EPODE_MOE_GROUPED=${G:-0}
pending() { for s in $(seq 29000 1000 71000); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
[ "$(md5sum < $R/hf17/modeling_epode.py | cut -c1-8)" = f1fd0d34 ] || { echo "SMOKE wrong modeling file" > $O/res.txt; exit 1; }
while :; do
  while pending; do sleep 60; done
  ( flock 9; pending && exit 75; while pgrep -f 'fulleval7b.py --ckpt' > /dev/null; do sleep 60; done
    t0=$(date +%s)
    $PY runs17/fulleval7b.py --ckpt /opt/t18/xw23/avg_28000.f16.pt --out $O/a --mem-frac 0.30 --specs arc_challenge:0:16 piqa:0:16 > $O/a.log 2>&1 < /dev/null
    echo "rc=$? $(( $(date +%s) - t0 )) s" > $O/time.txt ) 9> /opt/t18/gpu.lock
  [ $? = 75 ] || break; sleep 5
done
python3 - $O <<'PY' > $O/res.txt
import json, sys
o = sys.argv[1]; r = {}
try: [r.update(v) for v in json.load(open(f'{o}/a/summary.json')).values()]
except Exception as e: print('SMOKE no summary', e); sys.exit()
ref = dict(arc_challenge=48.46, piqa=76.06)
print('SMOKE', open(f'{o}/time.txt').read().strip(), ' '.join(f"{t} {100 * r[t]['acc_norm,none']:.2f} (ac18b38 {ref[t]})" for t in ref if t in r))
PY
