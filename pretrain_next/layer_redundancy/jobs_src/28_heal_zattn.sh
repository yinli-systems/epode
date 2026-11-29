# attention removed from the first 8 layers of the greedy attention-removal sequence (wo zeroed and frozen), KD-heal the rest
source /opt/pretrain_next/layer_redundancy/code/env.sh job_heal_zattn
cd $W/code
LA=$($PY -c "import json;print(json.dumps(sorted(json.load(open('$W/results/greedy_attn.json'))['history'][8]['removed'])))")
RX=$($PY -c "import json;l=json.loads('$LA');print('^(?!blocks\\\\.(' + '|'.join(map(str,l)) + ')\\\\.attn\\\\.wo\\\\.)')")
echo "greedy attn 8: $LA  train-only: $RX"
CUDA_VISIBLE_DEVICES= $PY export_student.py --spec "{\"zero_attn\": $LA}" --out $W/ckpt/student_zattn8.pt | cut -c1-80
VAL=40 TRAIN_ONLY="$RX" lockrun ./heal.sh heal_zattn8 $W/ckpt/student_zattn8.pt 2e-4 240 > $W/logs/heal_zattn8.log 2>&1
grep -E '"event": "(train_only|val|saved_final|done)"' $W/logs/heal_zattn8.log | cut -c1-160 | tail -4
[ -f $W/ckpt/heal_zattn8_final.pt ] && rm -f $W/ckpt/student_zattn8.pt
$PY -c "import torch;sd=torch.load('$W/ckpt/heal_zattn8_final.pt',map_location='cpu',mmap=True,weights_only=False)['model'];import json;l=json.loads('$LA');print('wo still zero:',[float(sd[f'blocks.{i}.attn.wo.weight'].float().abs().max()) for i in l])"
./eval_ckpt.sh heal_zattn8 $W/ckpt/heal_zattn8_final.pt
./eval_gen.sh heal_zattn8 $W/ckpt/heal_zattn8_final.pt; grep FULLEVAL_DONE $W/logs/gen_heal_zattn8.log | cut -c1-160
