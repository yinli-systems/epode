#!/bin/bash
# New eval pod, 2026-11-15: v_a (best average, mix v8 era) combined with the first two mix-v9 checkpoints.
#   va9_h = v_a 1/2 + avg_31000 1/4 + avg_32000 1/4      va9_t = v_a 2/3 + avg_31000 1/6 + avg_32000 1/6
# Screened like v_a / v_b (screen.py: clean BPB on val_clean18 / 18b + dev splits; held-out only, no test items), with
# v_a and v_3132 re-screened on this pod as references (v_a's row from the old pod: 0.7603 / 0.7558, dev4 68.10, mmlu_dev
# 51.08, so this also checks that the screen reproduces). The candidate with the lower BPB, if it beats v_a on BPB and
# dev4, gets the full suite (evalpod_avg8.sh, pseudo step 27950). Log: /opt/t18/soup2728/soup5.log (SOUPVA9 lines).
D=/opt/t18/soup2728; X=/opt/t18/xw23; R=/opt/keyframe-v12-20261106; PY=/opt/omni-tide-20261102/.venv/bin/python
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 TOKENIZERS_PARALLELISM=false \
       PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1 HF_ALLOW_CODE_EVAL=1
say() { echo "$(date -u +%T) SOUPVA9 $*" >> $D/soup5.log; }
cd $R || exit 1
W=/workspace/kf_eval28/soups; m=$(cat $W/v_a.f16.pt.md5)
[ "$(md5sum < $D/v_a.f16.pt 2>/dev/null | cut -c1-32)" = "$m" ] || { cp $W/v_a.f16.pt $D/v_a.f16.pt.part && mv $D/v_a.f16.pt.part $D/v_a.f16.pt; }
[ "$(md5sum < $D/v_a.f16.pt | cut -c1-32)" = "$m" ] || { say "v_a md5 MISMATCH"; exit 1; }
for st in 31000 32000; do f=$X/avg_$st.f16.pt; m2=$(cat /workspace/kf_eval28/avg8q/avg_$st.f16.pt.md5)
  [ "$(md5sum < $f 2>/dev/null | cut -c1-32)" = "$m2" ] || { cp /workspace/kf_eval28/avg8q/avg_$st.f16.pt $f.part && mv $f.part $f; }
  [ "$(md5sum < $f | cut -c1-32)" = "$m2" ] || { say "$st md5 MISMATCH"; exit 1; }; done   # evalpod_avg8.sh removes local copies after scoring
[ -s $D/va9_h.f16.pt ] || $PY $D/soup3.py $D/va9_h.f16.pt $D/v_a.f16.pt:1/2 $X/avg_31000.f16.pt:1/4 $X/avg_32000.f16.pt:1/4 > $D/build_va9_h.log 2>&1
[ -s $D/va9_t.f16.pt ] || $PY $D/soup3.py $D/va9_t.f16.pt $D/v_a.f16.pt:2/3 $X/avg_31000.f16.pt:1/6 $X/avg_32000.f16.pt:1/6 > $D/build_va9_t.log 2>&1
say "built $(grep -ah SOUP3_OK $D/build_va9_h.log $D/build_va9_t.log | cut -c1-80 | tr '\n' ' ')"
pending() { local d s n; d=$(ls -d /opt/t18/avg8q/res_avg_*/DONE 2>/dev/null | sed 's/.*res_avg_\([0-9]*\).*/\1/' | sort -n | tail -1); d=${d:-29000}
  for s in $((d + 1000)) $((d + 2000)); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
for it in v_a=$D/v_a.f16.pt va9_h=$D/va9_h.f16.pt va9_t=$D/va9_t.f16.pt v_3132=$D/v_3132.f16.pt; do n=${it%%=*}; f=${it#*=}
  grep -q "\"name\": \"$n\"" $D/screen3.jsonl 2>/dev/null && continue
  ( flock 9; $PY $D/screen.py --ckpt $f --name $n --out $D/screen3.jsonl --dev $D/tasks_dev --vc $D/valclean --mem-frac 0.5 > $D/screen3_$n.log 2>&1 ) 9> /opt/t18/gpu.lock
  say "screened $n rc=$? $(grep -a "\"name\": \"$n\"" $D/screen3.jsonl | cut -c1-260)"
done
best=$(python3 - $D/screen3.jsonl <<'PY'
import json, sys
R = {r['name']: r for r in map(json.loads, open(sys.argv[1]))}
a = R['v_a']; c = [R[n] for n in ('va9_h', 'va9_t') if n in R]
c = [r for r in c if r['bpb_clean'] < a['bpb_clean'] and r['dev4'] >= a['dev4'] - 0.3]
print(min(c, key=lambda r: r['bpb_clean'])['name'] if c else 'none')
PY
)
say "best candidate: $best"; [ "$best" = none ] && exit 0
q=$D/q_$best; mkdir -p $q; ln -f $D/$best.f16.pt $D/avg_27950.f16.pt; md5sum < $D/$best.f16.pt | cut -c1-32 > $q/avg_27950.f16.pt.md5
cd /opt/t18 && KF_Q=$q KF_L=$D KF_O=$D/full_$best KF_ONCE=1 bash /opt/t18/evalpod_avg8.sh 27950 27950 >> $D/full_$best.log 2>&1
say "full $best rc=$? $(tail -1 $D/full_$best/summary.jsonl 2>/dev/null)"
