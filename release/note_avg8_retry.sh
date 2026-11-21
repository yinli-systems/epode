#!/bin/bash
# Note avg8 (no BOS) again after an out-of-memory failure: waits until Canto's avg8 run has freed the GPU memory, batch 32
R=/opt/keyframe-v12-20261106; PY=/opt/relvenv/bin/python; O=/opt/rel/eval; cd $R
export HF_HOME=/opt/hf17 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
log() { echo "$(date -u +%T) $*" | tee -a /opt/rel/score.log; }
until [ -e $O/canto_avg8_nb/DONE ] || grep -q "LE canto_avg8_nb" /opt/rel/score.log; do sleep 15; done
rm -rf $O/note_avg8p_nb
$PY -m lm_eval --model hf --model_args "pretrained=/opt/rel/note,trust_remote_code=True,dtype=bfloat16,add_bos_token=False,max_length=4096" \
  --include_path $R/evals17/tasks --seed 1234 --confirm_run_unsafe_code --log_samples --output_path $O/note_avg8p_nb \
  --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq --num_fewshot 0 --batch_size 32 > $O/note_avg8p_nb.log 2>&1 \
  && touch $O/note_avg8p_nb/DONE; log "LE note_avg8p_nb (retry) rc=$?"; log "NOTE_AVG8_RETRY_DONE"
