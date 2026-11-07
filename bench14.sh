#!/bin/bash
# Throughput bench for v14 candidates: 40 steps per case, no checkpoints, no DiLoCo.
# usage: bench14.sh "cfg:micro:fp8 cfg:micro:fp8 ..."   (fp8 is "", moe or dense,moe; write "-" for none)
# Prints one BENCH line per case: median tok/s over steps 20-40, peak reserved GiB, final loss.
R=/opt/keyframe-v12-20261106; cd "$R"
ulimit -n 524288
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor14 OMP_NUM_THREADS=8
PY=/opt/omni-tide-20261102/.venv/bin/python
. ./v13_mix.env
mkdir -p runs14/bench
for case in $1; do
  IFS=: read -r cfg micro fp8 <<< "$case"; [ "$fp8" = "-" ] && fp8=""
  tag="$(basename $cfg .json)_m${micro}_${fp8:-bf16}"; log=runs14/bench/$tag.log
  timeout 900 $PY train_text13.py --reels $R/reels13 --cfg $R/$cfg --steps 20000 --micro $micro --accum $((256/micro)) --lr 2e-3 \
    --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 500 --mix "$KF_MIX" --stop-step 40 --out runs14/bench/$tag --no-save --fp8 "$fp8" > $log 2>&1
  rc=$?
  $PY - "$log" "$tag" "$rc" <<'PYX'
import json, sys, statistics
log, tag, rc = sys.argv[1:]
rows = []
for l in open(log, errors='ignore'):
    if l.startswith('{'):
        try: rows.append(json.loads(l))
        except Exception: pass
s = [r for r in rows if 'tok_s' in r and r['step'] >= 20]
oom = any('OutOfMemory' in l for l in open(log, errors='ignore'))
if s:
    print(f"BENCH {tag} tok_s {statistics.median(r['tok_s'] for r in s):.0f} peak_gib {max(r['peak_gib'] for r in s)} loss {s[-1]['loss']} rc {rc}", flush=True)
else:
    print(f"BENCH {tag} FAILED rc {rc} oom {oom}", flush=True)
PYX
  rm -rf runs14/bench/$tag
done
echo BENCH_DONE $(date -u +%H:%M:%S)
