#!/bin/bash
# On the RTX PRO 6000 pod, once both BBH queues are done:
#  1. lm-eval parity of CUDA-graph generation: gsm8k_cot (first 128 problems, 8-shot) with EPODE_FAST_GEN=0 and =1;
#  2. use it for the reruns only if per-item answers agree >= 95% and the scores differ by <= 3 points;
#  3. rerun MATH (1024 tokens; subtasks in two queues) and GSM8K (512 tokens) as three concurrent queues.
printf %s 剪辑小模型 > /proc/$$/comm 2>/dev/null
cd /opt/剪辑小模型; P=/opt/剪辑小模型/results/parity_fastgen; mkdir -p $P; L=$P/decision.log
while pgrep -f "run_gen.sh 8000 bbh" > /dev/null; do sleep 30; done
export HF_HOME=/opt/剪辑小模型/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for f in 0 1; do
  t0=$(date +%s)
  EPODE_FAST_GEN=$f ./venv/bin/剪辑小模型 -m lm_eval --model hf --model_args pretrained=/opt/剪辑小模型/step_8000/hf,trust_remote_code=True,dtype=bfloat16,add_bos_token=True \
      --tasks gsm8k_cot --num_fewshot 8 --limit 128 --batch_size 64 --output_path $P/fast$f --log_samples --seed 1234 > $P/fast$f.log 2>&1
  echo "$(date -u +%T) parity run EPODE_FAST_GEN=$f rc=$? $(( $(date +%s) - t0 )) s" >> $L
done
FAST=$(./venv/bin/python - $P <<'PY'
import glob, json, sys
P = sys.argv[1]; r = {}
for f in (0, 1):
    rows = [json.loads(l) for l in open(glob.glob(f'{P}/fast{f}/**/samples_gsm8k_cot_*.jsonl', recursive=True)[0])]
    r[f] = {(x['doc_id'], x['filter']): (x['filtered_resps'][0], x['exact_match']) for x in rows}
keys = sorted(set(r[0]) & set(r[1]))
agree = sum(r[0][k][0] == r[1][k][0] for k in keys) / len(keys)
em = {f: sum(r[f][k][1] for k in keys) / len(keys) for f in (0, 1)}
ok = agree >= 0.95 and abs(em[0] - em[1]) <= 0.03
print(f'agree {agree:.3f} em_slow {em[0]:.3f} em_fast {em[1]:.3f} -> {"FAST" if ok else "SLOW"}', file=sys.stderr)
print(1 if ok else 0)
PY
)
echo "$(date -u +%T) decision EPODE_FAST_GEN=$FAST ($(grep -h 'it/s\]' $P/fast0.log | tail -1 | tr -d '\r' | grep -o '\[[0-9:]*' | head -1) slow vs $(grep -h 'it/s\]' $P/fast1.log | tail -1 | tr -d '\r' | grep -o '\[[0-9:]*' | head -1) fast)" >> $L
export EPODE_FAST_GEN=$FAST
G=max_gen_toks=1024
setsid nohup bash run_gen2.sh 8000 minerva_math_algebra:4:64:$G minerva_math_precalc:4:64:$G minerva_math_geometry:4:64:$G minerva_math_counting_and_prob:4:64:$G > /dev/null 2>&1 < /dev/null &
sleep 20
setsid nohup bash run_gen2.sh 8000 minerva_math_intermediate_algebra:4:64:$G minerva_math_prealgebra:4:64:$G minerva_math_num_theory:4:64:$G > /dev/null 2>&1 < /dev/null &
sleep 20
setsid nohup bash run_gen2.sh 8000 gsm8k_cot:8:96:max_gen_toks=512 > /dev/null 2>&1 < /dev/null &
echo "$(date -u +%T) reruns started with EPODE_FAST_GEN=$FAST" >> $L
