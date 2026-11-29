#!/bin/bash
# usage: run_web.sh <src> <list file> <parallel>   (resumable: finished files are skipped via .done markers)
cd /opt/pretrain_next/data500b; export PYTHONPATH=worker_lib HF_HOME=/opt/hf_home
cat "$2" | xargs -P "$3" -I{} taskset -c 64-127,192-255 venv/bin/python sources/ar/adapt_web.py "$1" {}
