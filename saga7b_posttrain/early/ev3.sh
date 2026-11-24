#!/bin/bash
# usage: ev.sh NAME CKPT -> full eval into $L/eval/NAME; stages run in parallel to fill the GPU (~125 GB free when not training)
set -u; source /opt/saga_loop/code/env.sh
N=$1; CK=$2; O=$L/eval/$N; H=$L/hfx/$N; mkdir -p $O; cd $CHAT
VP=/opt/saga_chat/vplug:$CHAT:$HERE
echo "EV_START $N $(date -u)"
if [ ! -f $H/model.safetensors.index.json ]; then rm -rf $H
  $PY_TRAIN $CHAT/export_small.py saga7b $CK $H > $O/export.log 2>&1 || { echo EXPORT_FAIL; tail $O/export.log; exit 1; }
  $PY_TRAIN $HERE/saga_deep_v2_tech.py patch-longctx $H --max-seq 32768 --theta-local 100000.0 --theta-global ${EV_THETA_G:-0.0} >> $O/export.log 2>&1
fi
waitvram 110
# phase A: torch evals + ifeval + chat gen together
[ -f $O/mc.json ] || (cd $ROOT; ABF_THETA_G=${EV_THETA_G:-0} $PY_TRAIN $L/code/abf_run.py $ROOT/fast_mc.py --ckpt $CK --out $O/mc.json --budget 32768 > $O/mc.log 2>&1) &
[ -f $O/genA/summary.json ] || (cd $ROOT; ABF_THETA_G=${EV_THETA_G:-0} EPODE_FAST_GEN=1 $PY_TRAIN $L/code/abf_run.py $ROOT/runs17/fulleval7b.py --ckpt $CK --out $O/genA --mem-frac 0.10 \
   --specs gsm8k_cot:8:64 humaneval:0:64 mbpp:3:32 > $O/genA.log 2>&1) &
sleep 60
ls $O/ifeval/*/results_*.json >/dev/null 2>&1 || (retry env PYTHONPATH=/opt/saga_chat/vplug $PY_VLLM -m lm_eval --model vllm --model_args pretrained=$H,dtype=bfloat16,gpu_memory_utilization=0.12,seed=1234,max_model_len=4096,attention_backend=TRITON_ATTN,enforce_eager=True \
    --tasks ifeval --apply_chat_template --batch_size auto --seed 1234 --output_path $O/ifeval > $O/ifeval.log 2>&1) &
sleep 150
[ -s /opt/chat17/chat_eval/$N.jsonl ] || (retry env PYTHONPATH=$VP $PY_VLLM $L/code/chat_eval_ft.py $N $H --util 0.12 > $O/chat_gen.log 2>&1) &
wait
# phase B: long-context + judge together
[ -f $O/niah.json ] || (retry env PYTHONPATH=$VP $PY_VLLM $L/code/niah.py $H $O/niah.json > $O/niah.log 2>&1) &
sleep 150
$PY_VLLM $L/code/rep.py /opt/chat17/chat_eval/$N.jsonl > $O/rep.json 2>$O/rep.err
[ -f /opt/chat17/chat_eval/judge2_$N.json ] || retry $PY_VLLM $L/code/judge.py $N 0.17 > $O/judge2.log 2>&1
[ -f /opt/chat17/chat_eval/judge3_$N.json ] || retry $PY_VLLM $L/code/judge3.py $N 0.17 > $O/judge3.log 2>&1
[ -f $O/loopstress.json ] || retry env PYTHONPATH=$VP $PY_VLLM $L/code/loopstress.py $H $O/loopstress.json > $O/loopstress.log 2>&1
wait
python3 $L/code/summ.py $N | tee -a /workspace/saga_loop/LOG.md
echo "EV_DONE $N $(date -u)"
