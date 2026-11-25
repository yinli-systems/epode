#!/bin/bash
# fast_probe2.sh (MI/AC/CK env, default 2/8/0) "TAG|LC_FP8|LC_FAST" ... : K1 config (x24q, pack_k2_16k, 16k, theta_g 4e6, micro 2 / accum 8 / ckpt 0, lr 1.5e-5,
# same seed -> same batches) run to step 30, then killed (no checkpoint). Prints tok/s at 20/30, peak, loss at 1/10/20/30.
source /opt/saga_loop/code/env.sh; cd $CHAT; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INIT=/opt/t18ev/final27/ckpt/x24q.f16.pt; DATA=$L/data/pack_k2_16k; OUT=$L/logs/fast_probe.txt
for cfg in "$@"; do
  IFS='|' read -r TAG F8 FA <<< "$cfg"; LG=$L/logs/fp_$TAG.log; rm -rf $L/runs/fast_probe
  LC_FP8=$F8 LC_FAST=$FA LC_THETA_G=4000000 LC_SEQ=16384 LC_CKPT=${CK:-0} timeout 900 $PY_TRAIN $L/code/lc_train.py --kind saga7b --init $INIT --data $DATA \
    --out $L/runs/fast_probe --steps 15000 --micro ${MI:-2} --accum ${AC:-8} --lr 1.5e-5 --emb-lr 5e-6 --warmup 100 --no-reinit-special \
    --val-every 100000 --save-every 100000 > $LG 2>&1 &
  P=$!
  for i in $(seq 1 170); do grep -q '"step": 30,' $LG && break; kill -0 $P 2>/dev/null || break; sleep 5; done
  kill $P 2>/dev/null; sleep 15
  python3 - "$TAG" "$F8" "$FA" "$LG" <<'PY' | tee -a $OUT
import json, sys
tag, f8, fa, lg = sys.argv[1:]
r = {}
for l in open(lg):
    if l.startswith('{') and '"loss"' in l:
        try: d = json.loads(l); r[d['step']] = d
        except Exception: pass
g = lambda s, k: r.get(s, {}).get(k, 'NA')
err = '' if 30 in r else 'FAIL ' + ' | '.join(l.strip()[:160] for l in open(lg) if 'Error' in l or 'error' in l)[-400:]
print(tag, f"fp8={f8 or '-'}", f"fast={fa or '-'}", 'tok20', g(20, 'tok_s'), 'tok30', g(30, 'tok_s'), 'peak', g(30, 'peak_gib'),
      'loss', g(1, 'loss'), g(10, 'loss'), g(20, 'loss'), g(30, 'loss'), 'gn30', g(30, 'gnorm'), err)
PY
done
