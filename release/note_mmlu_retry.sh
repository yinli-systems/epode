#!/bin/bash
# Note MMLU 5-shot (no BOS) again after an out-of-memory failure in the parallel run: waits for the other parallel Note
# runs (PAR_NOTE_DONE), batch 8
R=/opt/keyframe-v12-20261106; PY=/opt/relvenv/bin/python; O=/opt/rel/eval; cd $R
export HF_HOME=/opt/hf17 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
log() { echo "$(date -u +%T) $*" | tee -a /opt/rel/score.log; }
until grep -q PAR_NOTE_DONE /opt/rel/score.log; do sleep 15; done
rm -rf $O/note_mmlup_nb
$PY -m lm_eval --model hf --model_args "pretrained=/opt/rel/note,trust_remote_code=True,dtype=bfloat16,add_bos_token=False,max_length=4096" \
  --include_path $R/evals17/tasks --seed 1234 --confirm_run_unsafe_code --log_samples --output_path $O/note_mmlup_nb \
  --tasks mmlu --num_fewshot 5 --batch_size 8 > $O/note_mmlup_nb.log 2>&1 \
  && touch $O/note_mmlup_nb/DONE; log "LE note_mmlup_nb (retry) rc=$?"; log "NOTE_MMLU_RETRY_DONE"
