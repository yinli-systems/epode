#!/bin/bash
# GPU checks and scores of the release folders (RTX PRO 6000 eval pod; run through runs17/mid41/lockrun_v3.sh):
#  1. parity_release.py for note / verse / canto (folder loaded as the card says vs the native training model)
#  2. controls: Verse / Canto avg8 with lm-eval --model hf from the release folders (references 62.97 / 67.43, suite_small.sh)
#  3. Note: lm-eval 0.4.13 suite of the 7B tier (avg8 0-shot, MMLU 5-shot, MMLU-Pro 5-shot, GSM8K 8-shot CoT,
#     HumanEval / HumanEval+ 0-shot, MBPP / MBPP+ task defaults), BOS prepended, max length 4096, seed 1234
#  4. Canto: full suite again (tokenizer fix), then C-Eval option rotation: final_mid16 vs its E06 start (final.pt)
# usage: score_rel.sh   (outputs in /opt/rel/eval, progress in /opt/rel/score.log)
R=/opt/keyframe-v12-20261106; PY=/opt/relvenv/bin/python; O=/opt/rel/eval; mkdir -p $O; cd $R || exit 1
export HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  KF_ATTN=$(cat /opt/ev/ATTN 2>/dev/null || echo flex) PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace
log() { echo "$(date -u +%T) $*" | tee -a /opt/rel/score.log; }
until grep -q EXPORT2_DONE /opt/rel/export2.log 2>/dev/null; do sleep 30; done
until grep -q "EXPORT_OK canto" /opt/rel/export_canto.log 2>/dev/null; do sleep 30; done
until grep -q "EXPORT_OK verse" /opt/rel/export_vpt.log 2>/dev/null; do sleep 30; done
until grep -q "EXPORT_OK canto" /opt/rel/export_e06.log 2>/dev/null; do sleep 30; done
log "SCORE_REL start"
$PY release/parity_release.py note /opt/ev41/small/note.pt /opt/rel/note --cfg $R/kf13_cfg.json --cpu > $O/parity_note.log 2>&1
$PY release/parity_release.py verse /workspace/keyframe_v12_20261106/ckpt15_mid/step_0002000.pt /opt/rel/verse --cfg $R/kf14_A_cfg.json > $O/parity_verse.log 2>&1
$PY release/parity_release.py canto /workspace/keyframe_v12_20261106/e06mid16x2/soup/soup_1000_2000.pt /opt/rel/canto > $O/parity_canto.log 2>&1
$PY release/parity_release.py verse /workspace/keyframe_v12_20261106/ckpt14_1b/step_0024000.pt /opt/rel/verse_pt24000 --cfg $R/kf14_A_cfg.json > $O/parity_verse_pt24000.log 2>&1
$PY release/parity_release.py canto /workspace/keyframe_v12_20261106/e06/final.pt /opt/rel/canto_e06 > $O/parity_canto_e06.log 2>&1
log "PARITY $(grep -h -E '^PARITY|^DTYPES|^GEN|^CPU' $O/parity_*.log | tr '\n' ' ' | cut -c1-1500)"
le() { n=$1; d=$2; shift 2
  [ -s $O/$n/DONE ] && return
  $PY -m lm_eval --model hf --model_args "pretrained=$d,trust_remote_code=True,dtype=bfloat16,add_bos_token=True,max_length=4096" \
    --include_path $R/evals17/tasks --seed 1234 --confirm_run_unsafe_code --log_samples --output_path $O/$n "$@" > $O/$n.log 2>&1 \
    && touch $O/$n/DONE; log "LE $n rc=$? $(grep -E '^\|' $O/$n.log | grep -vE 'stderr|^\|Tasks|^\|-' | tr -s ' ' | tr '\n' ' ' | cut -c1-900)"; }
A8=hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq
le verse_avg8 /opt/rel/verse --tasks $A8 --num_fewshot 0 --batch_size 64
le canto_avg8 /opt/rel/canto --tasks $A8 --num_fewshot 0 --batch_size 32
le note_avg8 /opt/rel/note --tasks $A8 --num_fewshot 0 --batch_size 64
le note_mmlu /opt/rel/note --tasks mmlu --num_fewshot 5 --batch_size 32
le note_pro /opt/rel/note --tasks leaderboard_mmlu_pro --num_fewshot 5 --batch_size 16
le note_gen /opt/rel/note --tasks gsm8k_cot,humaneval,humaneval_plus,mbpp,mbpp_plus --batch_size 64
# Canto: the earlier suite_small.sh scores used transformers' tiktoken conversion, whose <|endoftext|> id is 100256 (cl100k: 100257),
# so BOS was an untrained row; the whole suite is re-run from the corrected release folder
le canto_mmlu /opt/rel/canto --tasks mmlu --num_fewshot 5 --batch_size 16
le canto_pro /opt/rel/canto --tasks leaderboard_mmlu_pro --num_fewshot 5 --batch_size 8
le canto_gen /opt/rel/canto --tasks gsm8k_cot,humaneval,humaneval_plus,mbpp,mbpp_plus --batch_size 32
$PY release/ceval_rotation.py $O/ceval_rotation.json canto_e06=/opt/rel/canto_e06 canto=/opt/rel/canto > $O/ceval_rotation.log 2>&1
log "CEVAL $(grep CEVAL_ROT_DONE $O/ceval_rotation.log | cut -c1-600 | tr '\n' ' ')"
log "SCORE_REL_DONE"
# parity again for every folder, with the final modeling_epode.py (fp32 norms / router / lambdas, fp32 bias buffers)
mkdir -p $O/p2
$PY release/parity_release.py note /opt/ev41/small/note.pt /opt/rel/note --cfg $R/kf13_cfg.json --cpu > $O/p2/parity_note.log 2>&1
$PY release/parity_release.py verse /workspace/keyframe_v12_20261106/ckpt15_mid/step_0002000.pt /opt/rel/verse --cfg $R/kf14_A_cfg.json > $O/p2/parity_verse.log 2>&1
$PY release/parity_release.py verse /workspace/keyframe_v12_20261106/ckpt14_1b/step_0024000.pt /opt/rel/verse_pt24000 --cfg $R/kf14_A_cfg.json > $O/p2/parity_verse_pt24000.log 2>&1
$PY release/parity_release.py canto /workspace/keyframe_v12_20261106/e06mid16x2/soup/soup_1000_2000.pt /opt/rel/canto > $O/p2/parity_canto.log 2>&1
$PY release/parity_release.py canto /workspace/keyframe_v12_20261106/e06/final.pt /opt/rel/canto_e06 > $O/p2/parity_canto_e06.log 2>&1
log "PARITY2 $(for f in $O/p2/parity_*.log; do echo "[$(basename $f .log)] $(grep -h -E "^PARITY|^DTYPES|^CPU" $f | tr "\n" " ")"; done | tr "\n" " " | cut -c1-2500)"
log "PARITY2_DONE"
# the scores for the cards: no BOS token, as every earlier table (Saga, public baselines, suite_small.sh): add_bos_token=False
le2() { n=$1; d=$2; shift 2
  [ -s $O/$n/DONE ] && return
  $PY -m lm_eval --model hf --model_args "pretrained=$d,trust_remote_code=True,dtype=bfloat16,add_bos_token=False,max_length=4096" \
    --include_path $R/evals17/tasks --seed 1234 --confirm_run_unsafe_code --log_samples --output_path $O/$n "$@" > $O/$n.log 2>&1 \
    && touch $O/$n/DONE; log "LE $n rc=$? $(grep -E "^\|" $O/$n.log | grep -vE "stderr|^\|Tasks|^\|-" | tr -s " " | tr "\n" " " | cut -c1-900)"; }
le2 verse_avg8_nb /opt/rel/verse --tasks $A8 --num_fewshot 0 --batch_size 64
le2 canto_avg8_nb /opt/rel/canto --tasks $A8 --num_fewshot 0 --batch_size 32
le2 note_avg8_nb /opt/rel/note --tasks $A8 --num_fewshot 0 --batch_size 64
le2 note_mmlu_nb /opt/rel/note --tasks mmlu --num_fewshot 5 --batch_size 32
le2 note_pro_nb /opt/rel/note --tasks leaderboard_mmlu_pro --num_fewshot 5 --batch_size 16
le2 note_gen_nb /opt/rel/note --tasks gsm8k_cot,humaneval,humaneval_plus,mbpp,mbpp_plus --batch_size 64
log "NOBOS_DONE"
# final parity pass with the final release files (fused kernels only for the 7B shapes; tokenizer without token_type_ids)
mkdir -p $O/p3
$PY release/parity_release.py note /opt/ev41/small/note.pt /opt/rel/note --cfg $R/kf13_cfg.json --cpu > $O/p3/parity_note.log 2>&1
$PY release/parity_release.py verse /workspace/keyframe_v12_20261106/ckpt15_mid/step_0002000.pt /opt/rel/verse --cfg $R/kf14_A_cfg.json > $O/p3/parity_verse.log 2>&1
$PY release/parity_release.py verse /workspace/keyframe_v12_20261106/ckpt14_1b/step_0024000.pt /opt/rel/verse_pt24000 --cfg $R/kf14_A_cfg.json > $O/p3/parity_verse_pt24000.log 2>&1
$PY release/parity_release.py canto /workspace/keyframe_v12_20261106/e06mid16x2/soup/soup_1000_2000.pt /opt/rel/canto > $O/p3/parity_canto.log 2>&1
$PY release/parity_release.py canto /workspace/keyframe_v12_20261106/e06/final.pt /opt/rel/canto_e06 > $O/p3/parity_canto_e06.log 2>&1
log "PARITY3 $(for f in $O/p3/parity_*.log; do echo "[$(basename $f .log)] $(grep -h -E "^PARITY|^GEN|^CPU" $f | tr "\n" " ")"; done | tr "\n" " " | cut -c1-3000)"
log "PARITY3_DONE"
# keep the GPU lock until the parallel Note runs (par_note.sh) are finished
until grep -q PAR_NOTE_DONE /opt/rel/score.log; do sleep 30; done
log "SCORE_REL_ALL_DONE"
# and for the Note avg8 retry
until grep -q NOTE_AVG8_RETRY_DONE /opt/rel/score.log; do sleep 30; done
log "SCORE_REL_ALL_DONE2"
# and for the Note MMLU retry
until grep -q NOTE_MMLU_RETRY_DONE /opt/rel/score.log; do sleep 30; done
log "SCORE_REL_ALL_DONE3"
