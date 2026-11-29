# re-run of the control's evals (the first try hit a duplicate-engine-module bug in build_any's full-checkpoint path, fixed)
source /opt/pretrain_next/layer_redundancy/code/env.sh job_control_eval
cd $W/code
./eval_ckpt.sh control_ce_x24q $W/ckpt/control_ce_x24q_final.pt
./eval_gen.sh control_ce_x24q $W/ckpt/control_ce_x24q_final.pt; grep FULLEVAL_DONE $W/logs/gen_control_ce_x24q.log | cut -c1-160
