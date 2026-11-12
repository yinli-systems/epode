#!/bin/bash
# Everyday generations: best 500M (v13 mid 2, step 1000), best 1B (mid15 step 2000), best 3.3B (E06 soup 1000+2000).
cd /opt/keyframe-v12-20261106; PY=/opt/剪辑小模型/venv/bin/剪辑小模型; C=/opt/eval1b/ckpt; O=/opt/eval1b/everyday50; mkdir -p $O
B=$PWD:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace:/opt/eval1b/stubs:/opt/eval1b
export PYTHONUNBUFFERED=1
[ -s $C/e06_soup_1000_2000.pt ] || { cp /workspace/keyframe_v12_20261106/e06soup/soup_1000_2000.pt $C/e06_soup_1000_2000.pt.part && mv $C/e06_soup_1000_2000.pt.part $C/e06_soup_1000_2000.pt; }
mkdir -p /opt/eval1b/e06code && cp -n /workspace/keyframe_v12_20261106/e06/code/*.py /opt/eval1b/e06code/
PYTHONPATH=$B $PY /opt/eval1b/gen50.py --model kf --ckpt $C/note500m_mid2_step1000.pt --cfg kf13_cfg.json --name "Note 0.5B (mid-training final)" --prompts /opt/eval1b/prompts50.json --out $O/note_0p5b.jsonl >> $O/run.log 2>&1
PYTHONPATH=$B $PY /opt/eval1b/gen50.py --model kf --ckpt $C/runs14_mid15_step_0002000.pt --cfg kf14_A_cfg.json --name "Verse 1B (mid-training final)" --prompts /opt/eval1b/prompts50.json --out $O/verse_1b.jsonl >> $O/run.log 2>&1
PYTHONPATH=/opt/eval1b/e06code:$B $PY /opt/eval1b/gen50.py --model e06 --ckpt $C/e06_soup_1000_2000.pt --name "Canto 3.3B (mid-training soup 1000+2000)" --prompts /opt/eval1b/prompts50.json --out $O/canto_3p3b.jsonl >> $O/run.log 2>&1
echo RUN50_DONE >> $O/run.log
