source /opt/pretrain_next/layer_redundancy/code/env.sh job_single
cd $W/code && ./run_ablate.sh $W/results/ablate_single.jsonl $(ls $W/code/variants/single_*.json)
