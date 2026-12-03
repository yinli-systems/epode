#!/bin/bash
# hum_probe.sh (FLAGSHIP pod; 2026-12-03 01:25Z): ingest_hf.py probe on one representative of each new humanities source (downloads ONE
# file each; prints columns, 3 sample rows, rendered length). Log: /opt/flag_setup/humanities/probe.log
cd /opt/fd1t; export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp HF_HUB_OFFLINE=0
for s in zh_law_statutes zh_classical_gujilab zh_classical_daizhige zh_tcm_pretrain pol_law ffw_philosophy; do
  echo "===== $s"; timeout 900 nice -n 19 taskset -c 0-21 /opt/fd1t/venv/bin/python code/ingest_hf.py probe $s 2>&1 | grep -v -i warn | cut -c1-700
done > /opt/flag_setup/humanities/probe.log 2>&1
echo PROBE_DONE >> /opt/flag_setup/humanities/probe.log
