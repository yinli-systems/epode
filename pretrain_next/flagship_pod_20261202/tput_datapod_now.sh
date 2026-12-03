#!/bin/bash
# tput_datapod_now.sh: the data pod's 205,168 tok/s (4M) was measured
# on 11-30; today its CPUs carry the full data pipeline (the governor caps data work while GPUs run). Re-measure 4M now, same harness and
# settings as the reference (NVLS on, Intel default CPU sets), with the stuck 13.9 GB process on GPU0 ignored as in production.
export GPU_IGNORE_PIDS=37504 UV_CACHE_DIR=/opt/cache/uv PIP_CACHE_DIR=/opt/cache/pip HF_HOME=/opt/hf_home VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv TMPDIR=/opt/tmp
O=/opt/pretrain_next/checks/tput_datapod_now.txt; echo "$(date -u +%T) start; load $(cut -d' ' -f1-3 /proc/loadavg); nf5_maxi $(cat /opt/fd1t/logs/nf5_maxi)" > $O
cd /opt/pretrain_next/rebuild_owner/tools; bash run_v3fix_4m.sh datapod_4M_now > /opt/pretrain_next/checks/tput_datapod_now.out 2>&1
echo "$(date -u +%T) done; load $(cut -d' ' -f1-3 /proc/loadavg)" >> $O
/opt/te-venv/bin/python -c "
import json
for r in ('v3fix_4M_fa1cta','datapod_4M_now'):
    try:
        L=[json.loads(l) for l in open('/dev/shm/extreme_tp_20261129/runs/'+r+'/log.jsonl')]; v=[(e['step'],round(e['tok_s'])) for e in L if 'tok_s' in e]
        print('TPUT', r, v, 'peak', max(e.get('peak_gib',0) for e in L))
    except Exception as e: print('TPUT', r, 'ERR', e)" >> $O 2>&1
