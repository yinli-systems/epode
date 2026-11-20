#!/bin/bash
# speed40c: frame-studio is stopped with
# its own frame_down.sh after NO_AUTOSTART; this script finishes the max-autotune arm, then on the free GPU runs
# fp8x (FP8 experts, micro 8, expandable segments), bf16m16 and fp8m16 (micro 16 x accum 16, same 1.05M tokens/step),
# and both (FP8 + autotune, micro 8) if both pass. Then frame-studio is brought back (rm NO_AUTOSTART, frame_up.sh,
# frame_autostart.sh as before) and mid40 resumes at micro 8 with the best micro-8 setting; micro-16 numbers are
# recorded for the decision (micro 16 does not fit beside frame-studio).
# Speed A/B on the live mid40 run.
# 1. wait for runs7b/mid40/step_0000250.pt, stop the mid40 supervisor + trainer by PID (no step lost)
# 2. arms from that checkpoint, same batches, 100 steps each (250 -> 350), no checkpoints, GPU counters sampled per arm:
#    bf16 (as run) | fp8 (KF_FP8_MOE=1) | tune (KF_COMPILE_MODE=max-autotune-no-cudagraphs) | both (if both pass)
#    pass: tok/s >= +5% (fp8) / +3% (tune) / +8% (both), mean train-loss diff over steps 280-350 <= +0.005 on identical
#    batches, validation BPB at 350 no worse by > 0.003, max grad norm < 1.5x bf16, no NaN
# 3. restart run_mid40.sh with the winning settings; decision in /opt/t18/speed40.json (reused by go_mid41)
R=/opt/keyframe-v12-20261106; cd $R; L=/opt/t18/speed40.log; J=/opt/t18/speed40.json
say() { echo "$(date -u +%FT%T) SPEED40 $*" | tee -a $L; }

PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 \
       TORCHINDUCTOR_CACHE_DIR=$R/.inductor7b OMP_NUM_THREADS=8 KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 \
       KF_OPT17=2 KF_PROFILE_AT=0 KF_VAL_EVERY=50 KF_VAL_DOCS=150
. $R/runs7b/mid40cfg/mix_mid40.env; M=$R/runs7b/mid40cfg/reels_mid40; MIX=$($PY mix13.py $M "$KF_MIX")
counters() {  # out file: GPM counters every 2 s while the arm runs past its warm-up
  /opt/t18/nvmlvenv/bin/python - $1 > /dev/null 2>&1 <<'PYC' &
import sys, time, json, pynvml as N
N.nvmlInit(); h = N.nvmlDeviceGetHandleByIndex(0)
K = ['SM_UTIL', 'SM_OCCUPANCY', 'ANY_TENSOR_UTIL', 'DRAM_BW_UTIL']; ids = [getattr(N, 'NVML_GPM_METRIC_' + k) for k in K]
f = open(sys.argv[1], 'a')
while True:
    s1 = N.nvmlGpmSampleAlloc(); s2 = N.nvmlGpmSampleAlloc(); N.nvmlGpmSampleGet(h, s1); time.sleep(2); N.nvmlGpmSampleGet(h, s2)
    g = N.c_nvmlGpmMetricsGet_t(); g.version = N.NVML_GPM_METRICS_GET_VERSION; g.numMetrics = len(K); g.sample1 = s1; g.sample2 = s2
    for j, i in enumerate(ids): g.metrics[j].metricId = i
    N.nvmlGpmMetricsGet(g)
    r = {k: round(g.metrics[j].value, 1) for j, k in enumerate(K)}
    r.update(t=time.time(), sm_mhz=N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM), watts=N.nvmlDeviceGetPowerUsage(h) / 1000)
    f.write(json.dumps(r) + '\n'); f.flush(); N.nvmlGpmSampleFree(s1); N.nvmlGpmSampleFree(s2)
PYC
  echo $!
}
run() {  # arm
  local a=$1 o=runs7b/sp40_$1; rm -rf $o; mkdir -p $o; ln runs7b/mid40/step_0000250.pt $o/step_0000250.pt
  local c=$(counters logs/speed40_$a.gpm.jsonl)
  ( case $a in fp8) export KF_FP8_MOE=1;; tune) export KF_COMPILE_MODE=max-autotune-no-cudagraphs;;
               both) export KF_FP8_MOE=1 KF_COMPILE_MODE=max-autotune-no-cudagraphs;; fp8x|fp8m4) export KF_FP8_MOE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;;
               bf16m4|bf16m16) export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;;
               fp8m16) export KF_FP8_MOE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;; esac
    ulimit -n 524288
    timeout 5400 $PY train_text13.py --reels $M --cfg $R/kf7b65_cfg.json --steps 1500 --micro ${MICRO:-8} --accum $((256 / ${MICRO:-8})) \
      --lr 3e-4 --emb-lr 6e-5 --flat-lr 1e-4 --router-bias-lr 3e-3 --warmup 100 --decay-steps 1400 --no-save --stop-step 350 \
      --worker-id 0 --num-workers 1 --init /opt/t18ev/stable3_eval/weights/xa11.f16.pt --resume --mix "$MIX" --out $o --share-gpu \
      > logs/speed40_$a.log 2>&1 ); local rc=$?
  kill $c 2>/dev/null; cp $o/log.jsonl logs/speed40_$a.jsonl 2>/dev/null; rm -f $o/step_0000250.pt; echo $rc
}
judge() {  # arm min_speedup
  python3 - $1 $2 <<'PY'
import json, sys, statistics as st
a, need = sys.argv[1], float(sys.argv[2])
def rd(x):
    try: return [json.loads(l) for l in open(f'/opt/keyframe-v12-20261106/logs/speed40_{x}.jsonl')]
    except FileNotFoundError: return []
def steps(L): return {r['step']: r for r in L if 'loss' in r and 'tok_s' in r}
def val(L):
    v = [r['mean'] for r in L if r.get('event') == 'val' and r.get('step', 0) > 250]; return v[-1] if v else None
def gpm(x):
    try: G = [json.loads(l) for l in open(f'/opt/keyframe-v12-20261106/logs/speed40_{x}.gpm.jsonl')]
    except FileNotFoundError: return {}
    G = G[len(G) // 3:]                        # skip compile / warm-up
    return {k: round(st.mean(g[k] for g in G), 1) for k in ('SM_UTIL', 'SM_OCCUPANCY', 'ANY_TENSOR_UTIL', 'DRAM_BW_UTIL', 'sm_mhz', 'watts')} if G else {}
B, F = rd('bf16'), rd(a); b, f = steps(B), steps(F)
ks = sorted(k for k in b if k in f and k >= 280)
if len(ks) < 4: print(json.dumps(dict(arm=a, ok=False, why='too few steps', steps=len(ks), gpm=gpm(a)))); sys.exit()
tb = st.median(b[k]['tok_s'] for k in ks); tf = st.median(f[k]['tok_s'] for k in ks); d = [f[k]['loss'] - b[k]['loss'] for k in ks]
vb, vf = val(B), val(F); dv = None if vb is None or vf is None else vf - vb
gb = max(b[k].get('gnorm', 0) for k in ks); gf = max(f[k].get('gnorm', 0) for k in ks); nan = any(x != x for x in d)
ok = a == 'bf16' or ((not nan) and tf / tb >= need and st.mean(d) <= 0.005 and dv is not None and dv <= 0.003 and gf < 1.5 * gb)
print(json.dumps(dict(arm=a, ok=ok, steps=len(ks), tok_s=tf, tok_s_bf16=tb, speedup=round(tf / tb, 4), mean_loss_diff=round(st.mean(d), 5),
                      max_abs_loss_diff=round(max(map(abs, d)), 5), val_bpb=vf, val_bpb_bf16=vb, max_gnorm=gf, max_gnorm_bf16=gb, nan=nan, gpm=gpm(a))))
PY
}


FS=/workspace/frame-studio-b300-20261116
while ps -eo args | grep -q "[t]rain_text13.py.*runs7b/sp40_tune"; do sleep 30; done
pkill -f "nvmlvenv/bin/python - logs/speed40_tune.gpm.jsonl" 2>/dev/null
cp runs7b/sp40_tune/log.jsonl logs/speed40_tune.jsonl 2>/dev/null; rm -f runs7b/sp40_tune/step_0000250.pt
jb0=$(judge bf16 1.0); jt=$(judge tune 1.03); say "tune $jt"
say "GPU now: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
say "arm fp8x rc=$(run fp8x)"; jf=$(judge fp8x 1.05); say "fp8x (micro 8) $jf"
jbo=null
if echo "$jf" | grep -q '"ok": true' && echo "$jt" | grep -q '"ok": true'; then
  say "arm both rc=$(run both)"; jbo=$(judge both 1.08); say "both $jbo"
fi
say "arm bf16m16 rc=$(MICRO=16 run bf16m16)"; j16=$(judge bf16m16 0.0); say "bf16m16 vs bf16 m8 $j16"
say "arm fp8m16 rc=$(MICRO=16 run fp8m16)"; jf16=$(judge fp8m16 0.0); say "fp8m16 vs bf16 m8 $jf16"
use=""
echo "$jbo" | grep -q '"ok": true' && use="KF_FP8_MOE=1 KF_COMPILE_MODE=max-autotune-no-cudagraphs PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
[ -z "$use" ] && echo "$jf" | grep -q '"ok": true' && use="KF_FP8_MOE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
[ -z "$use" ] && echo "$jt" | grep -q '"ok": true' && use="KF_COMPILE_MODE=max-autotune-no-cudagraphs"
printf '{"bf16": %s, "tune": %s, "fp8x": %s, "both": %s, "bf16m16": %s, "fp8m16": %s, "use": "%s", "micro": 8}\n' "$jb0" "${jt:-null}" "${jf:-null}" "$jbo" "${j16:-null}" "${jf16:-null}" "$use" > $J
say "decision for micro 8 (beside frame-studio): '${use:-bf16 as before}'"
# bring frame-studio back the way it was running (its own scripts), then resume mid40 beside it
rm -f $FS/NO_AUTOSTART
say "frame-studio: frame_up.sh"; timeout 1800 bash $FS/frame_up.sh >> $FS/autostart.log 2>&1 < /dev/null
( cd $FS && START_UTC=now nohup setsid bash frame_autostart.sh >> autostart.log 2>&1 < /dev/null & )
say "frame-studio: $(curl -s -m 5 -o /dev/null -w %{http_code} 127.0.0.1:4321/api/health) engine, GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
( [ -n "$use" ] && export $use; export KF_MICRO=8; ulimit -n 524288; nohup setsid bash runs17/mid40/run_mid40.sh > /dev/null 2>&1 < /dev/null & )
say "mid40 resumed (micro 8, '${use:-bf16}')"; say SPEED40_DONE
