#!/bin/bash
# hf_core_first.sh: on the HF path Instella runs 3.8 and XVERSE 1.75
# requests/s (their own MoE code), so the whole 23-group suite would take days. Stop their all-groups runs (exact PIDs, logged) and run
# the core groups first (avg8, MMLU, GSM8K, HumanEval, MBPP, CMMLU, MMLU/CMMLU cloze, EpodeCode e/m), then UEval and the heavy extras,
# each model through the shared start gate (gated_run.sh). JetMoE and EMO follow the same plan. Ling-mini (48 req/s) keeps its run.
L=/opt/peer_eval/KILL_LOG.txt; cd /opt/peer_eval
chk(){ local c; c=$(tr '\0' ' ' < /proc/$1/cmdline 2>/dev/null); case "$c" in $2) return 0;; esac; echo "skip $1: $c"; return 1; }
chk 1434977 "bash /opt/peer_eval/staging_1315/fix_instella_minicpm5.sh*" && kill 1434977 && echo "$(date -u +%FT%TZ) stopped Instella->JetMoE lane 1434977" >> $L
chk 1434984 "venv_hf/bin/python run_model_hf.py peer_amd__Instella*" && kill 1434984 && echo "$(date -u +%FT%TZ) stopped Instella all-groups run 1434984 (3.8 req/s; core groups first)" >> $L
chk 1320543 "bash run_hf_queue3.sh c*" && kill 1320543 && echo "$(date -u +%FT%TZ) stopped HF lane c 1320543" >> $L
chk 1441056 "/opt/omni-tide-20261102/.venv/bin/python run_model_hf.py peer_xverse*" && kill 1441056 && echo "$(date -u +%FT%TZ) stopped XVERSE all-groups run 1441056 (1.75 req/s; core groups first)" >> $L
sleep 10; rm -f run_share/amd__Instella-MoE-16B-A3B-Base run_share/xverse__XVERSE-MoE-A4.2B
CORE=avg8,mmlu5,gsm8k_cot8,humaneval0,mbpp_lf3,cmmlu0,mmlu_cloze5,cmmlu_cloze5,epodecode0
REST=ueval0,epodecode_hv0,gpqa0,supergpqa0,lblimp0,lambada0,ranli0,ragi_logic0,mmlupro5,mmluproc5,rbbh_fs3,rbbh_cot3,epbf_math0,epbf_code0
lane(){ local m=$1 py=$2 off=$3 need=$4
  for G in $CORE $REST; do
    env HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=$off PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 HF_BS=32 \
      UEVAL_LOG=results/$m/ueval_items.jsonl bash gated_run.sh $need $m logs/run_hf_$m.log $py run_model_hf.py peer_$m models/$m results/$m $G
  done; }
source env.sh
( lane amd__Instella-MoE-16B-A3B-Base venv_hf/bin/python 0 56; lane jetmoe__jetmoe-8b venv_hf/bin/python 0 40 ) > /dev/null 2>&1 &
( lane xverse__XVERSE-MoE-A4.2B /opt/omni-tide-20261102/.venv/bin/python 1 76; lane allenai__Emo_1b14b_1T /opt/omni-tide-20261102/.venv/bin/python 1 52 ) > /dev/null 2>&1 &
echo started
