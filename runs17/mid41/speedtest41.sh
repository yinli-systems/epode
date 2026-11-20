#!/bin/bash
# Speed A/B before mid41. Same start (stable3 step 8,000 full
# state), same mix and batches, 90 steps each, no checkpoints. Arms:
#   bf16   as run so far
#   fp8    KF_FP8_MOE=1 (kern/moe_fp8.py: row-wise FP8 expert forward + data-gradient GEMMs, bf16 weight gradients)
#   tune   KF_COMPILE_MODE=max-autotune-no-cudagraphs (inductor autotuning; the old ab_compile_n.sh never ran)
#   both   fp8 + tune, only if both pass
# An arm passes if tokens/s >= +3% (tune) / +5% (fp8) over bf16 and the mean loss difference over steps 8030-8090 is
# <= +0.005, validation BPB at step 8100 no worse by > 0.003, max grad norm < 1.5x bf16, no NaN. Result and choice: /opt/t18/speed41.json (env line "use": KF_... settings for mid41).
R=/opt/keyframe-v12-20261106; cd $R; J=/opt/t18/speed41.json; L=/opt/t18/speed41.log
say() { echo "$(date -u +%FT%T) SPEED41 $*" | tee -a $L; }
run() {  # arm
  local a=$1 o=runs7b/mid41_sp_$1; rm -rf $o; mkdir -p $o; ln runs7b/stable3_8000/step_0008000.pt $o/step_0008000.pt
  ( export KF_SOLO=1 KF_WORKER=1 KF_OUT=$o KF_STEPS=27000 KF_DECAY_STEPS=19000 KF_STOP=8100 KF_LR=4e-4 KF_FLAT_LR=1.2e-4 \
           KF_ANNEAL_START=2000 KF_ANNEAL_TO=3.7022388e-4 KF_PROFILE_AT=0 KF_NO_SAVE=1 KF_NO_KEEPER=1 \
           KF_MIX_ENV=$R/runs7b/mid41cfg/mix_mid41.env KF_REELS=$R/runs7b/mid41cfg/reels_mid41 KF_SAVE_EVERY=1000 KF_OPT17=2 \
           KF_VAL_EVERY=50 KF_VAL_DOCS=150 KF_EXTRA=--share-gpu
    case $a in fp8) export KF_FP8_MOE=1;; tune) export KF_COMPILE_MODE=max-autotune-no-cudagraphs;;
               both) export KF_FP8_MOE=1 KF_COMPILE_MODE=max-autotune-no-cudagraphs;; esac
    timeout 5400 bash runs17/stable3/launch_7b_x.sh stable 8 > logs/speed41_$a.log 2>&1 ); echo $?
  cp $o/log.jsonl logs/speed41_$a.jsonl 2>/dev/null; rm -f $o/step_0008000.pt
}
judge() {  # arm min_speedup -> prints PASS/FAIL json line
  python3 - $1 $2 <<'PY'
import json, sys, statistics as st
a, need = sys.argv[1], float(sys.argv[2])
def rd(x):
    try: L = [json.loads(l) for l in open(f'/opt/keyframe-v12-20261106/logs/speed41_{x}.jsonl') if '"loss"' in l]
    except FileNotFoundError: return {}
    return {r['step']: r for r in L}
b, f = rd('bf16'), rd(a)
ks = sorted(k for k in b if k in f and k >= 8030)
if len(ks) < 4: print(json.dumps(dict(arm=a, ok=False, why='too few steps', steps=len(ks)))); sys.exit()
tb = st.median(b[k]['tok_s'] for k in ks); tf = st.median(f[k]['tok_s'] for k in ks); d = [f[k]['loss'] - b[k]['loss'] for k in ks]
def val(x):
    try: v = [json.loads(l) for l in open(f'/opt/keyframe-v12-20261106/logs/speed41_{x}.jsonl') if '"event": "val"' in l]
    except FileNotFoundError: return None
    return v[-1]['mean'] if v else None
vb, vf = val('bf16'), val(a); dv = (vf - vb) if (vb is not None and vf is not None) else None
gb = max(b[k].get('gnorm', 0) for k in ks); gf = max(f[k].get('gnorm', 0) for k in ks)
nan = any(x != x for x in d)
ok = (not nan) and tf / tb >= need and st.mean(d) <= 0.005 and dv is not None and dv <= 0.003 and gf < 1.5 * gb
print(json.dumps(dict(arm=a, ok=ok, steps=len(ks), tok_s=tf, tok_s_bf16=tb, speedup=round(tf / tb, 4), mean_loss_diff=round(st.mean(d), 5),
                      max_abs_loss_diff=round(max(map(abs, d)), 5), val_bpb=vf, val_bpb_bf16=vb, val_diff=None if dv is None else round(dv, 5),
                      max_gnorm=gf, max_gnorm_bf16=gb, nan=nan)))
PY
}
say "start bf16"; say "bf16 rc=$(run bf16)"
say "start fp8"; say "fp8 rc=$(run fp8)"; jf=$(judge fp8 1.05); say "fp8 $jf"
say "start tune"; say "tune rc=$(run tune)"; jt=$(judge tune 1.03); say "tune $jt"
use=""
if echo "$jf" | grep -q '"ok": true' && echo "$jt" | grep -q '"ok": true'; then
  say "start both"; say "both rc=$(run both)"; jb=$(judge both 1.08); say "both $jb"
  echo "$jb" | grep -q '"ok": true' && use="KF_FP8_MOE=1 KF_COMPILE_MODE=max-autotune-no-cudagraphs"
fi
[ -z "$use" ] && echo "$jf" | grep -q '"ok": true' && use="KF_FP8_MOE=1"
[ -z "$use" ] && echo "$jt" | grep -q '"ok": true' && use="KF_COMPILE_MODE=max-autotune-no-cudagraphs"
printf '{"fp8": %s, "tune": %s, "both": %s, "use": "%s"}\n' "${jf:-null}" "${jt:-null}" "${jb:-null}" "$use" > $J
say "decision: '${use:-bf16 as before}'"
