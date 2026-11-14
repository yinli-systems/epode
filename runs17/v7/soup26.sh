#!/bin/bash
# Step-26000 pause: the three-step average 25000 + 25500 + 26000 (each the mean of both workers) and its scores.
# usage: soup26.sh mean            (pod M: avg_25500 from the two 25500 exports, then the three-step average)
#        soup26.sh run A|B|C       queue sets: A = M while its main queues run (avg8 + CSQA, MMLU, GSM8K);
#                                  B = N after its main queues (MATH, MMLU-Pro half 1); C = M after its main queues
#                                  (MMLU-Pro half 2, HumanEval(+), MBPP(+)). Fewer processes with larger caps and
#                                  smaller first batches than the main suite, so no task restarts after an OOM.
R=/opt/keyframe-v12-20261106; X=/opt/t18/xw23; O=/opt/t18/ev23_26000/soup; mkdir -p $O; cd $R
export PYTHONPATH=/opt/t18/mathlibs:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace HF_HOME=/opt/hf17 HF_ALLOW_CODE_EVAL=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
PY=/opt/omni-tide-20261102/.venv/bin/python; ulimit -n 524288
export KF_MOE_GROUPED=1   # grouped-GEMM experts (fastmoe_check.py: same as the loop within its own noise; 1.7x scoring, 1.6x generation)
SF=$X/soup_25000_25500_26000.f16.pt
q() { n=$1; f=$2; sh=$3; shift 3; [ "$sh" = - ] && sh="" || sh="--shard $sh"
      $PY runs17/fulleval7b.py --ckpt $SF --out $O/$n --mem-frac $f $sh --specs "$@" > $O/$n.log 2>&1 < /dev/null &
      sleep 3; }
case $1 in
mean)
  A25=/opt/t18/xw6/avg_25000.f16.pt; [ -s $A25 ] || { echo "SOUP no $A25"; exit 1; }
  for f in $X/M_25500.f16.pt $X/N_25500.f16.pt $X/avg_26000.f16.pt; do [ -s $f ] || { echo "SOUP missing $f"; exit 1; }; done
  [ -s $X/avg_25500.f16.pt ] || { $PY xw20.py mean $X/avg_25500.f16.pt.part $X/M_25500.f16.pt $X/N_25500.f16.pt 2>&1 | tail -1 && mv $X/avg_25500.f16.pt.part $X/avg_25500.f16.pt; }
  [ -s $SF ] || { $PY xw20.py mean $SF.part $A25 $X/avg_25500.f16.pt $X/avg_26000.f16.pt 2>&1 | tail -1 && mv $SF.part $SF; }
  [ -s $SF ] && echo "$(date -u +%T) SOUP_READY $SF" || echo "SOUP mean failed" ;;
run)
  [ -s $SF ] || { echo "SOUP no $SF"; exit 1; }
  case $2 in
  A) q core 0.11 - arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,commonsense_qa:0:64
     q hs 0.11 - hellaswag:0:64
     q mmlu 0.12 - mmlu:5:32
     q gsm 0.12 - gsm8k_cot:8:64 ;;
  B) q math_ap 0.20 - minerva_math_algebra:4:64 minerva_math_prealgebra:4:64
     q math_ni 0.20 - minerva_math_num_theory:4:64 minerva_math_counting_and_prob:4:64 minerva_math_intermediate_algebra:4:64
     q math_gp 0.18 - minerva_math_geometry:4:64 minerva_math_precalc:4:64
     q pro0 0.22 0/2 leaderboard_mmlu_pro:5:16 ;;
  C) q pro1 0.22 1/2 leaderboard_mmlu_pro:5:16
     q he 0.15 - humaneval:0:64 humaneval_plus:0:64
     q mbpp 0.18 - mbpp:3:64 mbpp_plus:3:64 ;;
  esac
  wait
  for l in $O/*.log; do grep -q '^FULLEVAL_ALL_DONE' $l && echo "ok $(basename $l)" || echo "FAILED $(basename $l): $(grep -aE 'Error|Traceback' $l | tail -1 | cut -c1-160)"; done
  echo "$(date -u +%T) SOUP_DONE $2" ;;
esac
