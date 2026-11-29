# drop the first 4 layers of the greedy (BPB) removal sequence, KD-heal all parameters, evaluate; student export deleted after training
source /opt/pretrain_next/layer_redundancy/code/env.sh job_heal4
cd $W/code
L4=$($PY -c "import json;print(json.dumps(sorted(json.load(open('$W/results/greedy_layer.json'))['history'][4]['removed'])))")
echo "greedy 4: $L4"
CUDA_VISIBLE_DEVICES= $PY export_student.py --spec "{\"drop\": $L4}" --out $W/ckpt/student_greedy4.pt | cut -c1-80
VAL=40 lockrun ./heal.sh heal_greedy4 $W/ckpt/student_greedy4.pt 2e-4 240 > $W/logs/heal_greedy4.log 2>&1
grep -E '"event": "(val|saved_final|done)"' $W/logs/heal_greedy4.log | cut -c1-160 | tail -3
[ -f $W/ckpt/heal_greedy4_final.pt ] && rm -f $W/ckpt/student_greedy4.pt
./eval_ckpt.sh heal_greedy4 $W/ckpt/heal_greedy4_final.pt
./eval_gen.sh heal_greedy4 $W/ckpt/heal_greedy4_final.pt; grep FULLEVAL_DONE $W/logs/gen_heal_greedy4.log | cut -c1-160
