#!/bin/bash
# Baseline suites of the two base models, one model at a time (each suite fills the GPU: vLLM generation + sharded HF queues).
R=/opt/keyframe-v12-20261106/runs17/chat; C=/opt/chat17; W=$C/weights; X=$C/hfx
bash $R/suite_small.sh verse1b_base verse1b $W/verse1b_mid15_2000.pt $X/verse1b_base
bash $R/suite_small.sh canto3b_base canto3b $W/canto3b_soup_1000_2000.pt $X/canto3b_base
echo BASE_SUITES_DONE; tail -2 $C/eval/summary.jsonl
