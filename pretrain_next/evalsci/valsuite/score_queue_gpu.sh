#!/bin/bash
# GPU queue: score the 26 historical checkpoints on valsuite suite_v1 (see score_plan_zh.md). NOT RUN: needs an explicit OK.
# Each command takes the GPU lock on the new pod (or submit the Epode-pod lines to its lq scheduler instead).
# Copy the suite first: suite_v1/ (and this folder's *.py) to /opt/pretrain_next/evalsci/valsuite/ on the machine that runs it.
#   usage: bash score_queue_gpu.sh {epode|newpod}
# pod M is READ-ONLY: its checkpoints are scored on the new pod from copies in $V/../ckpt_copies.
set -e
V=/opt/pretrain_next/evalsci/valsuite; OUT=$V/scores; mkdir -p $OUT
PY=${PY:-/opt/omni-tide-20261102/.venv/bin/python}          # any env with torch + transformers + tokenizers
KF=/opt/keyframe-v12-20261106
LOCK="flock /opt/pretrain_next/.gpu_lock"
[ -d /opt/pretrain_next ] || LOCK=""                          # Epode pod / pod M: use their own scheduler instead of the lock
SAGA="--eot-token <|eot|> --end-token <|reserved_0|> --chat-kind saga7b --max-len 4096"
VERSE="--eot-token <|eot|> --end-token <|reserved_0|> --chat-kind verse1b --max-len 4096"
CANTO="--eot-token <|endoftext|> --end-token <|im_end|> --chat-kind canto3b --max-len 4096"
run() { name=$1; shift; [ -f $OUT/$name.json ] && return 0; echo "== evalsci valsuite: $name ($(date -u))"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
        $LOCK $PY $V/score_valsuite.py --suite $V/suite_v1 --out $OUT/$name.json "$@" 2>&1 | tail -3; }
case "$1" in
epode)
  HC="--hf-code /opt/epode_runs/init/saga_base_hf"; R=/opt/epode_runs
  run x24q_base --hf $R/init/saga_base_hf $SAGA
  for r in s1_saga_ri_lr2e-5 s3_saga_lr1e-5 pref1s3_saga ifrl3_saga ifagg2_saga; do run $r --hf $R/$r/hf $HC $SAGA; done
  run note_base --hf /opt/epode_posttrain_upgrade_20261126/weights/note $VERSE
  run note_instruct --hf $R/ifagg3_note/hf $VERSE
  run verse_instruct --hf $R/ifaggB_verse/hf $VERSE
  # run verse_base --hf <TO CONFIRM> $VERSE
  run canto_base --hf $R/init/canto_base_hf $CANTO
  # run canto_instruct --hf $R/mix_ifrl1_canto__antirep_canto_a0.7 $CANTO     # TO CONFIRM: weights + tokenizer in that dir
  ;;
newpod)
  C=$KF/kf7b65_cfg.json; S=/opt/pretrain_next/evalsci/ckpt_copies/saga_chat_runs; T="--tok $KF/tok17/bpe65536_r1.json --kf-root $KF"
  run x24q_tokfix_end --epode-ckpt /opt/saga_loop/ckpt/x24q_tokfix_end.f16.pt --epode-cfg $C $T $SAGA     # already on the new pod
  for r in tf_x24q_F3 sft3_x24q sft4_x24q coder1_x24q coder2_x24q v3mc_x24q v3mp_x24q dpo3m_x24q dpo4_x24q chat5_x24q; do
    ck=$(ls $S/$r/step_*.pt 2>/dev/null | tail -1); [ -n "$ck" ] && run $r --epode-ckpt $ck --epode-cfg $C $T $SAGA
  done
  # 2B dense: cfg TO CONFIRM (the f9216 dense init config written by build_chat5_f9216)
  # for s in 000500 001500 003000; do run dense2b_s$s --epode-ckpt $S/dense2b/kd/step_$s.pt --epode-cfg <TO CONFIRM> $T $SAGA; done
  ;;
*) echo "usage: $0 {epode|newpod}"; exit 2;;
esac
echo SCORE_QUEUE_DONE
