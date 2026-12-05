#!/bin/bash
# drop_slow.sh: stop Instella-MoE and XVERSE-MoE (HF path
# 3.8 / 1.75 requests/s: days for the suite). Exact PIDs, cmdline checked, logged. Then JetMoE and EMO run core groups first through the
# gate; they are dropped too if their first group is slow (checked by hand).
L=/opt/peer_eval/KILL_LOG.txt; cd /opt/peer_eval
for spec in "1463396:bash /opt/peer_eval/staging_1315/hf_core_first.sh*" "1463397:bash /opt/peer_eval/staging_1315/hf_core_first.sh*" \
            "1463398:bash gated_run.sh 56 amd__Instella*" "1463399:bash gated_run.sh 76 xverse*" "1463401:flock 9*" \
            "1478075:venv_hf/bin/python run_model_hf.py peer_amd__Instella*"; do
  p=${spec%%:*}; pat=${spec#*:}; c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
  case "$c" in $pat) kill $p && echo "$(date -u +%FT%TZ) dropped slow HF model run: PID $p ($(echo $c | cut -c1-70))" >> $L;; *) echo "skip $p '$c'";; esac
done
sleep 8; rm -f run_share/amd__Instella-MoE-16B-A3B-Base run_share/xverse__XVERSE-MoE-A4.2B
echo "$(date -u +%T) DROPPED Instella-MoE-16B-A3B and XVERSE-MoE-A4.2B (too slow on the HF path)" >> logs/run_hf_queue3.log
source env.sh
CORE=avg8,mmlu5,gsm8k_cot8,humaneval0,mbpp_lf3,cmmlu0,mmlu_cloze5,cmmlu_cloze5,epodecode0
REST=ueval0,epodecode_hv0,gpqa0,supergpqa0,lblimp0,lambada0,ranli0,ragi_logic0,mmlupro5,mmluproc5,rbbh_fs3,rbbh_cot3,epbf_math0,epbf_code0
lane(){ local m=$1 py=$2 off=$3 need=$4
  for G in $CORE $REST; do
    env HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=$off PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 HF_BS=32 \
      UEVAL_LOG=results/$m/ueval_items.jsonl bash gated_run.sh $need $m logs/run_hf_$m.log $py run_model_hf.py peer_$m models/$m results/$m $G
  done; }
( lane jetmoe__jetmoe-8b venv_hf/bin/python 0 40 ) > /dev/null 2>&1 &
( lane allenai__Emo_1b14b_1T /opt/omni-tide-20261102/.venv/bin/python 1 52 ) > /dev/null 2>&1 &
echo done
