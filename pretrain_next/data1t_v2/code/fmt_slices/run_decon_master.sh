#!/bin/bash
# run_decon_master.sh RAW WORK - flagship 13-gram decontamination (pipeline/decontam.py, master_index13) over the raw shards, 4 procs.
RAW=$1; WORK=$2; IN=/opt/fd1t/synth/_work/decon_in
rm -rf $IN; for s in fmt_follow concise_reason; do mkdir -p $IN/synth/$s
  for f in $RAW/$s/w*.jsonl.zst; do b=$(basename $f); ln -s $f $IN/synth/$s/part-$b; touch $IN/synth/$s/part-$b.fdone; done; done
cd /opt/fd1t/code/pipeline
exec taskset -c ${FMT_CPUS:-236-239} nice -n 19 /opt/fd1t/venv/bin/python decontam.py scan --index /opt/fd1t/decon/master_index13.npz --in-root $IN --groups synth --work $WORK --procs ${FMT_PROCS:-4}
