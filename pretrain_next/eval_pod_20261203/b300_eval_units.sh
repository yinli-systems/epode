#!/bin/bash
# b300_eval_units.sh STEP UNIT....
# Runs the given eval units of a flagship checkpoint on the B300, 4 at a time on the one GPU, with the eval pod's exact environment
# (venv, datasets, code, FastHFLM, same env switches) unpacked from /workspace/_eval_b300_xfer_20261204/, plus the math probe. The checkpoint
# is exported here from the training shards the flagship already offloads to /workspace/flagship_1t_ckpt (copied to local disk first:
# sequential reads only, no random access on the network mount). Unit JSONs land in /opt/flag_eval/results/step_NNNNNNN/units/ for relay.
set -u; STEP=$1; shift; UNITS="$*"; S=$(printf %07d $STEP); D=/opt/flag_eval; O=$D/results/step_$S; L=/opt/ab100_20261203/b300_eval_$STEP.log
X=/workspace/_eval_b300_xfer_20261204; say(){ echo "$(date -u +%T) $*" >> $L; }
probe(){ local t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md >/dev/null 2>&1; echo $(( ($(date +%s%N)-t0)/1000000 )); }
if [ ! -x /opt/omni-tide-20261102/.venv/bin/python ]; then
  ms=$(probe); say "probe $ms ms, fetching eval env"; [ $ms -gt 3000 ] && { say PROBE_SLOW; exit 1; }
  mkdir -p /opt/tmp/xfer; for f in eval_venv.tar.zst eval_data_code.tar.zst; do timeout 900 cp $X/$f /opt/tmp/xfer/$f; done
  for f in eval_venv.tar.zst eval_data_code.tar.zst; do zstd -dc /opt/tmp/xfer/$f | tar -C / -xf -; done; say "eval env unpacked"
fi
PY=/opt/omni-tide-20261102/.venv/bin/python; CFG=$D/full_C.json; C=$D/ckpt/step_$S.pt; mkdir -p $D/ckpt $O/units
if [ ! -s $C ]; then
  ms=$(probe); say "probe $ms ms, copying step $STEP shards"; [ $ms -gt 3000 ] && { say PROBE_SLOW; exit 1; }
  mkdir -p /opt/tmp/run; for r in 0 1; do timeout 1800 cp /workspace/flagship_1t_ckpt/flagship_1t_run/step_$S.pt.rank$r.pt /opt/tmp/run/; done
  say "shards copied: $(ls -la /opt/tmp/run | tail -2 | awk '{print $5}' | tr '\n' ' ')"
  /opt/te-venv/bin/python $D/export_eval_ckpt.py /opt/tmp/run/step_$S.pt $C >> $L 2>&1 || { say EXPORT_FAILED; exit 1; }
  rm -f /opt/tmp/run/step_$S.pt.rank*.pt; say "exported $C"
fi
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/opt/cache/triton HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=1 \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FE_FASTLL=1 \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
$PY $D/make_units.py $O all >> $L 2>&1 || { say "make_units failed"; exit 1; }
run_one(){ local name=$1 tasks nfs bs mb inc smp; IFS=$'\t' read -r _ tasks nfs bs mb inc smp < <(awk -F'\t' -v n=$name '$1 == n' $O/units.tsv)
  [ "$smp" = - ] && smp=""; [ "$inc" = 1 ] && inc=$D/lm_tasks || inc=""; local t0=$(date +%s)
  FE_SAMPLES=$smp FE_INCLUDE=$inc FE_MAXBS=$mb CUDA_VISIBLE_DEVICES=0 $PY $D/flag_eval.py $C $CFG $O/units/$name.json $tasks $nfs $bs > $O/units/$name.log 2>&1
  say "$name rc=$? $(( $(date +%s) - t0 )) s"; }
say "running on B300: $UNITS + math probe"; n=0
for u in $UNITS math_probe; do
  if [ $u = math_probe ]; then ( CUDA_VISIBLE_DEVICES=0 $PY $D/math_probe.py $C $D/results/math_probe_$STEP.json > $D/results/math_probe_$STEP.log 2>&1; say "math_probe rc=$?" ) &
  else run_one $u & fi
  n=$((n+1)); [ $((n % 4)) = 0 ] && wait -n
  while [ $(jobs -r | wc -l) -ge 4 ]; do wait -n; done
done
wait; say "B300_UNITS_DONE"
