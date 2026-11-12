#!/bin/bash
# Link this worker's half of every mix-v4 domain into /opt/data17/reels65/<name> (where launch_7b.sh looks), write the
# per-worker token counts, and generate mix7b65_v4.env. Nothing is copied or deleted; existing names are never replaced.
# usage: stage_v4.sh <worker 0|1>
W=$1; R=/opt/keyframe-v12-20261106; cd $R; T=/opt/data17/reels65
V19="wikilead19 wikisimple19 textbook19 medtext19 tbr19 mathshort19_minerva mathshort19_plain gsmx19_native gsmx19_cot gsmmeta19 arith19"
V20="dialog20 talk20 logic20 para20 ground20 zhwiki20 zhexam20 zhclue20"
FMT_C="b17_hellaswag b17_piqa b17_winogrande b17_arc b18_arc b17_csqa b17_sciq b17_siqa b17_qasc b17_triviaqa b17c_triviaqa b17_nq b17c_nq b17_squad b17_drop b17c_drop b17_gsm8k b17c_gsm8k_cot b17c_gsm8k_native b17_math b17c_math_minerva b17_cot_ecqa b17_cot_strategyqa b17_coqa b17_mmlupro_style b18_mcq4 b18_mcq10"
FMT_D="b17_race b17_mmlu_aux b17_medmcqa b17_medqa b17_aqua b17_logic_mc"
link() { [ -e $T/$2 ] && [ "$(readlink $T/$2)" != "$1" ] && { echo "REFUSED: $T/$2 exists and points elsewhere"; exit 1; }
         ls $1/*.u16 > /dev/null 2>&1 || { echo "MISSING: $1"; exit 1; }; ln -sfn $1 $T/$2; }
for d in $V19; do link /opt/data19/split/w$W/$d $d; done
for d in $V20; do link /opt/data20/out/w$W/$d $d; done
for d in $FMT_C; do link /opt/data17/reels65c/$d ${d}_c; done
for d in $FMT_D; do link /opt/data17/reels65d/$d ${d}_c; done
python3 - $V19 $V20 $(for d in $FMT_C $FMT_D; do echo ${d}_c; done) > /opt/t18/sizes_v4.json <<'PY'
import glob, json, os, sys
print(json.dumps({d: sum(os.path.getsize(f) for f in glob.glob(f'/opt/data17/reels65/{d}/*.u16')) // 2 for d in sys.argv[1:]}))
PY
python3 mix_v4.py mix7b65_v3.env mix7b65_v4.env /opt/t18/sizes_v4.json
. ./mix7b65_v4.env; for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do ls $T/$d/*.u16 > /dev/null 2>&1 || echo "MISSING DOMAIN $d"; done
python3 -c "
import sys; a=dict(x.split('=') for x in sys.argv[1].split(',')); print('stable domains', len(a), 'sum %.6f' % sum(map(float, a.values())))" "$KF_MIX"
sed -e "s#mix7b65_v3.env#mix7b65_v4.env#g" -e "2s/.*/# From step 15500: data mix v4 (mix_v4.py: v19 knowledge and math, v20 dialogue, logic, translation, grounding and Chinese, decontaminated benchmark formats); matrix LR falls linearly from 2.4e-3 to 6e-4 at the decay start (step 76800); gain and scalar parameters at 3e-4./" runs17/run18_v3.sh > runs17/run18_v4.sh
bash -n runs17/run18_v4.sh && grep -o "KF_LR=[^\"]*KF_SAVE_EVERY=500" runs17/run18_v4.sh; md5sum mix7b65_v4.env runs17/run18_v4.sh | cut -c1-10 | tr "\n" " "; echo STAGE_V4_DONE
