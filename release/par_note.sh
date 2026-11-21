#!/bin/bash
# Note suite (no BOS) as six parallel lm-eval processes on the same GPU, inside score_rel.sh's GPU lock.
# The sequential note_*_nb steps of score_rel.sh are marked skipped; score_rel.sh waits for PAR_NOTE_DONE before it ends.
R=/opt/keyframe-v12-20261106; PY=/opt/relvenv/bin/python; O=/opt/rel/eval; cd $R
export HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
for n in note_avg8_nb note_mmlu_nb note_pro_nb note_gen_nb; do
  [ -s $O/$n/DONE ] || { mkdir -p $O/$n; echo "skipped: run in parallel by par_note.sh" > $O/$n/DONE; }
done
log() { echo "$(date -u +%T) $*" | tee -a /opt/rel/score.log; }
run() { n=$1; shift
  $PY -m lm_eval --model hf --model_args "pretrained=/opt/rel/note,trust_remote_code=True,dtype=bfloat16,add_bos_token=False,max_length=4096" \
    --include_path $R/evals17/tasks --seed 1234 --confirm_run_unsafe_code --log_samples --output_path $O/$n "$@" > $O/$n.log 2>&1 \
    && touch $O/$n/DONE; log "LE $n rc=$?"; }
A8=hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq
run note_avg8p_nb --tasks $A8 --num_fewshot 0 --batch_size 64 &
run note_mmlup_nb --tasks mmlu --num_fewshot 5 --batch_size 32 &
run note_prop_nb --tasks leaderboard_mmlu_pro --num_fewshot 5 --batch_size 16 &
run note_gsmp_nb --tasks gsm8k_cot --batch_size 128 &
run note_hep_nb --tasks humaneval,humaneval_plus --batch_size 64 &
run note_mbppp_nb --tasks mbpp,mbpp_plus --batch_size 64 &
wait; log "PAR_NOTE_DONE"
