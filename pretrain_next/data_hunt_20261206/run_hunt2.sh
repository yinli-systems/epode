#!/bin/bash
# run_hunt2.sh (12-06 04:30 Dubai): pass 2 for the three sources pass 1 missed (code-qa via file read, cranecode 503, stem-heavy-crawl truncated line)
# network, nice 19); 2 score candidates + our own baselines + two 12-04 references with hunt_score.py on ONE GPU, claimed like
# run_step_eval.sh (reserved GPU first, else a free one of EVAL_GPUS) and only while no core eval phase is live (core_wait/<S>, v6 rule:
# per-1000-step core evals go first). Results: /opt/flag_eval/data_hunt/{samples/, hunt_scores.json, score.out, run.log}.
set -u; D=/opt/flag_eval; O=$D/data_hunt; L=$O/run.log; mkdir -p $O/samples2
PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}; FORCE_GPUS=${FORCE_GPUS:-2}
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home TRITON_CACHE_DIR=/opt/cache/triton \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_TELEMETRY=1 \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
say(){ echo "$(date -u +%T) $*" >> $L; }
until grep -q HUNT_DONE $L; do sleep 30; done; say "pass2 sampling start"
HF_HUB_OFFLINE=0 ONLY=calc_qa_f,dolmino_cranecode,dolmino_stemcrawl nice -n 19 $PY $O/sample_hunt.py $O/samples2 1200 > $O/sample2.out 2>&1; say "pass2 sampling rc=$? $(grep -c SAMPLED $O/sample2.out) sampled"
core_live(){ local f p; for f in $D/core_wait/*; do [ -e "$f" ] || continue; p=$(cat "$f" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
claim(){ while :; do core_live && { sleep 10; continue; }; g=$(take_reserved); [ -n "$g" ] && { echo $g; return; }
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " -v F=" $FORCE_GPUS " '($2 < 1024 || (index(F, " " $1 " ") && $2 < 4096)) && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done; sleep 5; done; }
g=$(claim); say "pass2 score on GPU $g"
CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $$ 0.9 >> $O/hold.log 2>&1 & hp=$!
S=$D/synth_research
t0=$(date +%s); SRC_GLOB="$O/samples2/*.jsonl" \
  ZH=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$g nice -n 5 $PY $O/hunt_score.py $O/hunt_scores2.json > $O/score2.out 2>&1
say "score rc=$? $(( $(date +%s) - t0 )) s"
kill $hp 2>/dev/null; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null; say "HUNT2_DONE (GPU $g released)"
