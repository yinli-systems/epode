#!/bin/bash
cd /opt/keyframe-v12-20261106
until grep -qE "DECON2_DONE" /opt/evals17/decon/fetch2.log 2>/dev/null; do sleep 30; done
RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2 nice -n 15 /opt/omni-tide-20261102/.venv/bin/python build_bench17.py --out /opt/data17/bench17 --cap 40000 > /opt/data17/bench17.log 2>&1

