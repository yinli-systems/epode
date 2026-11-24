#!/bin/bash
# cmp_one.sh NAME PATH KIND(hf|epode) UTIL MAXLEN : same lm-eval/vLLM protocol for every model -> $L/cmp/NAME
set -u; source /opt/saga_loop/code/env.sh; N=$1; P=$2; KIND=$3; U=$4; ML=$5; O=$L/cmp/$N; mkdir -p $O; cd $L
VP=/opt/saga_chat/vplug:$CHAT:$HERE
MA="pretrained=$P,dtype=bfloat16,gpu_memory_utilization=$U,seed=1234,max_model_len=4096,attention_backend=TRITON_ATTN,trust_remote_code=True"
[ $KIND = hf ] && TK="enable_thinking=False," || TK=""
ls $O/core/*/results_*.json >/dev/null 2>&1 || retry env PYTHONPATH=$VP $PY_VLLM -m lm_eval --model vllm --model_args $MA --tasks mmlu,arc_challenge,hellaswag,gsm8k_cot \
   --batch_size auto --seed 1234 --output_path $O/core > $O/core.log 2>&1
ls $O/ifeval/*/results_*.json >/dev/null 2>&1 || retry env PYTHONPATH=$VP $PY_VLLM -m lm_eval --model vllm --model_args ${TK}$MA --tasks ifeval --apply_chat_template \
   --batch_size auto --seed 1234 --output_path $O/ifeval > $O/ifeval.log 2>&1
[ -f $O/niah.json ] || { if [ $KIND = hf ]; then UTIL=$U retry env PYTHONPATH=$VP $PY_VLLM $L/code/niah_any.py $P $O/niah.json --hf --maxlen $ML > $O/niah.log 2>&1;
   else UTIL=$U retry env PYTHONPATH=$VP $PY_VLLM $L/code/niah_any.py $P $O/niah.json --maxlen $ML > $O/niah.log 2>&1; fi; }
CN=cmp_$N
[ -s /opt/chat17/chat_eval/$CN.jsonl ] || { if [ $KIND = hf ]; then retry env PYTHONPATH=$VP $PY_VLLM $L/code/chat_eval_ft.py $CN $P --hf --util $U > $O/chat_gen.log 2>&1;
   else retry env PYTHONPATH=$VP $PY_VLLM $L/code/chat_eval_ft.py $CN $P --util $U > $O/chat_gen.log 2>&1; fi; }
$PY_VLLM $L/code/rep.py /opt/chat17/chat_eval/$CN.jsonl > $O/rep.json 2>/dev/null
echo "CMP_ONE_DONE $N"
