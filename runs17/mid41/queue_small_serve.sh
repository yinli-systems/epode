#!/bin/bash
# RTX PRO 6000 pod, after the 30/70 merge scoring: (1) avg8 of Verse 1B and Note 0.5B through olmo_fast.py (lm-eval requests,
# packed scoring; control = Verse's lm-eval avg8 62.97 from the chat suite), (2) the matched-precision serving chain
# (parity gate, ours / vLLM x BF16 / FP8, 5 repeats per workload) on Saga x15m. Each GPU job waits via lockrun_v3.sh.
R=/opt/keyframe-v12-20261106; F=/opt/t18/fm; L=/opt/ev41/small/queue.log; say() { echo "$(date -u +%T) QSS $*" >> $L; }
until grep -q SCORE17_DONE /opt/ev41/run.log; do sleep 60; done       # after the step-17000 scoring
W=$F/vsaga; mkdir -p $W
[ -s $W/prompts.json ] || (cd $W && HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 /opt/ev/venv/bin/python $F/port11/parity_vllm.py prompts $W > $W/prompts.log 2>&1)
say "parity prompts: $(ls -la $W/prompts.json 2>&1 | cut -c1-80)"
T8=hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq
olmo() { n=$1; ck=$2; cfg=$3; tok=$4
  bash $F/lockrun_v3.sh /opt/ev41/small/$n.lockrun.log /opt/ev/run_olmo.sh $n $ck --cfg $R/$cfg --tokenizer $tok --tasks $T8
  say "$n $(grep -a -E '^OLMOFAST (arc|hella|piqa|wino|boolq|openbook|sciq)|RUN_OLMO_DONE|Error' /opt/ev/olmo/$n.log | tr '\n' ' ' | cut -c1-900)"; }
olmo verse1b /workspace/kf_eval41/oldpod_1121/verse_mid2000.pt kf14_A_cfg.json $R/tok/bpe49152.json
olmo note0p5b /opt/ev41/small/note.pt kf13_cfg.json /workspace/epode_hf/Note-0.5B-Base/tokenizer.json
export CK=/opt/ev41/ckpt/x15m.f16.pt PY=/opt/ev/venv/bin/python
for j in "parity fm_job21_fp8parity.sh" "m_ours_bf16 fm_job22_engine.sh ours bf16 main" "m_ours_fp8 fm_job22_engine.sh ours fp8 main" \
         "m_vllm_bf16 fm_job22_engine.sh vllm bf16 main" "m_vllm_fp8 fm_job22_engine.sh vllm fp8 main"; do
  set -- $j; name=$1; shift
  bash $F/lockrun_v3.sh $F/rv/$name.log $F/port11/"$@"
  say "$name done: $(grep -a -E 'FM2[12] .*(rc=|up=|parity|matrix|quality|control)' $F/rv/$name.log | tail -6 | cut -c1-300 | tr '\n' ' ')"
done
say QSS_DONE
