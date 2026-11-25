#!/bin/bash
# FP8 throughput + numerics probe (K1 paused): micro2/accum8/ckpt0, same seed/data as the BF16 probe; run to step 30, kill (no checkpoint)
source /opt/saga_loop/code/env.sh; cd $CHAT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=$L/logs/fp8_probe.txt; : > $R
run(){ F=$1; [ "$F" = bf16 ] && F=; LG=$L/logs/fp8p_$(echo ${1} | tr , _).log
  LC_FP8=$F LC_THETA_G=4000000 LC_SEQ=16384 LC_CKPT=0 timeout 700 $PY_TRAIN $L/code/lc_train.py --kind saga7b --init /opt/t18ev/final27/ckpt/x24q.f16.pt --data $L/data/pack_k2_16k \
    --out $L/runs/tp_probe --steps 400 --micro 2 --accum 8 --lr 1e-6 --emb-lr 1e-7 --warmup 5 --no-reinit-special --val-every 100000 --save-every 100000 > $LG 2>&1 &
  P=$!; for i in $(seq 1 140); do grep -q '"step": 30,' $LG && break; kill -0 $P 2>/dev/null || break; sleep 5; done
  T=$(grep '"step": 30,' $LG | grep -o '"tok_s": [0-9]*' | grep -o '[0-9]*'); K=$(grep '"step": 30,' $LG | grep -o '"peak_gib": [0-9.]*' | grep -o '[0-9.]*$')
  pkill -P $P; kill $P 2>/dev/null; sleep 10
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do [ "$(ps -o ppid= -p $p | tr -d ' ')" = 1 ] && kill $p; done; sleep 3
  echo "mode=$F tok_s_step30=${T:-FAIL} peak=${K:-?} err=$(grep -m1 -E 'Error|error:' $LG | cut -c1-200)" >> $R; }
run bf16; run dense; run dense,moe
python3 - <<'PY' >> $R
import json
def losses(f):
    out = {}
    for l in open(f):
        if '"loss"' in l:
            try: r = json.loads(l); out[r['step']] = round(r['loss'], 4)
            except Exception: pass
    return out
b = losses('/opt/saga_loop/logs/fp8p_bf16.log')
for t in ['dense', 'dense_moe']:
    try:
        f = losses(f'/opt/saga_loop/logs/fp8p_{t}.log'); c = sorted(set(b) & set(f))
        print('parity', t, [(s, b[s], f[s]) for s in c][-4:])
    except Exception as e: print('parity', t, 'ERR', e)
PY
echo FP8_PROBE_DONE >> $R
