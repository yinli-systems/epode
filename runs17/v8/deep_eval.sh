#!/bin/bash
# Eval pod, 2026-11-14 (deep evaluation of our best model on every other benchmark). Model: v_eq3 = soup6 + 27,000 +
# 28,000 (1/3 each). Every step holds /opt/t18/gpu.lock on its own and yields to our pending 1000-step checkpoints, so
# the 30,000 / 31,000 evals run first when they appear.
#   frontier: eval_frontier18.py (GPQA-Diamond, SuperGPQA, SimpleQA, HLE, AIME/HMMT, BBEH, CRUXEval, ARC-AGI-2, RULER;
#             LiveCodeBench needs the hub online and is skipped): first --control --size smoke (every scorer must read
#             100% on gold answers), then --size small on v_eq3
#   lm-eval:  fulleval7b.py, same harness as all our scores (no BOS, see unc_score.py)
# Results: /opt/t18/deep/<name>/ and one line per step in /opt/t18/deep/run.log (DEEP ...)
R=/opt/keyframe-v12-20261106; O=/opt/t18/deep; CK=/opt/t18/soup2728/v_eq3.f16.pt; mkdir -p $O; cd $R || exit 1
PY=/opt/omni-tide-20261102/.venv/bin/python; W=/workspace/kf_eval28/frontier18_data
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 \
       TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 EPODE_MOE_GROUPED=1
say() { echo "$(date -u +%T) DEEP $*" >> $O/run.log; }
pending() { local d s n; d=$(ls -d /opt/t18/avg8q/res_avg_*/DONE 2>/dev/null | sed 's/.*res_avg_\([0-9]*\).*/\1/' | sort -n | tail -1); d=${d:-29000}
  for s in $((d + 1000)) $((d + 2000)); do for n in avg_$s w1_$s; do [ -e /workspace/kf_eval28/avg8q/$n.f16.pt.md5 ] && [ ! -e /opt/t18/avg8q/res_$n/DONE ] && return 0; done; done; return 1; }
gpu() { while :; do while pending; do sleep 60; done
  ( flock 9; pending && exit 75; "$@" ) 9> /opt/t18/gpu.lock; rc=$?; [ $rc = 75 ] || return $rc; sleep 5; done; }
# frontier data from pod M (copied with md5 sums)
if [ ! -e $O/FRONTIER_DATA_OK ]; then
  mkdir -p /opt/evals17 /opt/data17 && cp -r $W/evals17/decon18 $W/evals17/gpqa /opt/evals17/ && cp $W/data17/*.json /opt/data17/ || { say "frontier data copy failed"; exit 1; }
  (cd $W && md5sum -c --quiet MD5SUMS) && touch $O/FRONTIER_DATA_OK || { say "frontier data md5 FAILED"; exit 1; }
fi
FT=gpqa_diamond,supergpqa,simpleqa,hle,math,bbeh,cruxeval,arc_agi2,ruler4k
step() { n=$1; shift; [ -s $O/$n.done ] && return; t0=$(date +%s); gpu "$@" > $O/$n.log 2>&1; rc=$?
  echo "rc=$rc $(( $(date +%s) - t0 ))s" > $O/$n.done; say "$n rc=$rc $(( ($(date +%s) - t0) / 60 )) min $(grep -a '^FULLEVAL_DONE\|^EVAL18\|^FRONTIER\|"score"' $O/$n.log | tail -3 | cut -c1-600 | tr '\n' ' ')"; }
step frontier_control $PY eval_frontier18.py --out $O/frontier_control.json --size smoke --control --tasks $FT --mem-frac 0.6
step frontier $PY eval_frontier18.py --ckpt $CK --out $O/frontier.json --size small --tasks $FT --mem-frac 0.6
F="$PY runs17/fulleval7b.py --ckpt $CK --mem-frac 0.6"
step bbh $F --out $O/bbh --specs bbh_cot_fewshot:3:32
step heldmath $F --out $O/heldmath --specs gsm8k_768:5:64 gsm_symbolic_1k,gsm_symbolic_p1_1k,gsm_symbolic_p2_1k:5:64 gsm_plus_nct:5:64
step mc0 $F --out $O/mc0 --specs commonsense_qa,siqa,mathqa,logiqa,medmcqa,medqa_4options,race:0:16 lambada_openai:0:16
step agieval $F --out $O/agieval --specs agieval_aqua_rat,agieval_logiqa_en,agieval_lsat_ar,agieval_sat_math:0:16
step ceval $F --out $O/ceval --specs ceval-valid:5:16
step code $F --out $O/code --specs mbpp:3:32 humaneval_plus:0:64 mbpp_plus:0:32
step qa $F --out $O/qa --specs triviaqa,nq_open:5:32 coqa:0:16 drop:3:16
step math $F --out $O/math --specs minerva_math:4:32
say DEEP_ALL_DONE
