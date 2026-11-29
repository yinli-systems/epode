source /opt/pretrain_next/layer_redundancy/code/env.sh job_greedy
cd $W/code
$PY analyze_ablate.py > $W/logs/analyze_ablate.log 2>&1
lockrun $PY greedy_drop.py --unit layer --steps 8 --out $W/results/greedy_layer.json > $W/logs/greedy_layer.log 2>&1; grep GREEDY $W/logs/greedy_layer.log
lockrun $PY greedy_drop.py --unit attn --steps 12 --out $W/results/greedy_attn.json > $W/logs/greedy_attn.log 2>&1; grep GREEDY $W/logs/greedy_attn.log
