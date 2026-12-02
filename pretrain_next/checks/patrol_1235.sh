#!/bin/bash
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/.cache TMPDIR=/opt/tmp PIP_CACHE_DIR=/opt/.cache/pip UV_CACHE_DIR=/opt/.cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/.cache/venv
date -u
df -h /opt | tail -1
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
cd /opt/fd1t
echo "== building"; ps -eo pid,etime,args | grep -E 'build_reels' | grep -v grep | awk '{print $1,$2,$NF,$(NF-1),$(NF-2),$(NF-3)}' | head
echo "== readiness"; timeout 300 bash code/fix_blockers/launch_readiness_check.sh 2>&1 | tail -25
echo "== 1B"
D=/opt/pretrain_next/dense1b_20261202
cat $D/current_tag 2>/dev/null
tail -c 600 $D/runs/main1b_cont/train.log 2>/dev/null | tr ',' '\n' | grep -E '"step"|"loss"|tok_s|"lr"' | tail -4
ls $D/runs/ 2>/dev/null
tail -5 $D/edu_autoadd.log 2>/dev/null
ps -eo pid,etime,args | grep -E 'torchrun|edu_autoadd|auto_eval_cont' | grep -v grep | cut -c1-160
tail -3 $D/eval_curve_main1b_cont.tsv 2>/dev/null
echo "== edu status"
for s in stackexchange pressbooks finepdfs_edu_en_top35 fineweb_edu_s5 finepdfs_edu_zh_top fwedu_zh_v21_45 cci3_hq dclm_hq2; do
 n=$(ls norm/*/$s 2>/dev/null | wc -l); f=$(ls clean/*/$s/*.fdone 2>/dev/null | wc -l); c=$(ls decon/text/*/$s/*.cdone 2>/dev/null | wc -l); g=$(ls dedup/sig/*$s* 2>/dev/null | wc -l)
 echo "$s norm=$n filt=$f decon=$c sig=$g"
done
echo "== logs"; ls -t code/fix_blockers/logs/ 2>/dev/null | head -8
tail -2 code/fix_blockers/logs/reels_fix_loop.log 2>/dev/null
cat /opt/backup_20261201/READINESS.txt 2>/dev/null | tail -5
