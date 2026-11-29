# continued-training control (x24q, CE, same recipe) -> how much does training on sub65 alone cost?
source /opt/pretrain_next/layer_redundancy/code/env.sh job_control
cd $W/code
VAL=40 lockrun ./control_ce.sh control_ce_x24q 2e-4 240 > $W/logs/control_ce_x24q.log 2>&1
grep -E '"event": "(val|saved_final|done)"' $W/logs/control_ce_x24q.log | cut -c1-160 | tail -3
./eval_ckpt.sh control_ce_x24q $W/ckpt/control_ce_x24q_final.pt
./eval_gen.sh control_ce_x24q $W/ckpt/control_ce_x24q_final.pt; grep FULLEVAL_DONE $W/logs/gen_control_ce_x24q.log | cut -c1-160
