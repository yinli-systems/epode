cd /opt/keyframe-v12-20261106/runs17 || exit 1
ps -eo args | grep -q '[t]rain_text13.py --\|^bash [r]uns17/run18' && { echo 'REFUSED: trainer or supervisor running'; exit 1; }
F=run18_v10.sh; [ -e $F.lr18_96k ] || cp -p $F $F.lr18_96k
sed -e "s/KF_LR=1.8e-3 KF_FLAT_LR=3e-4 KF_ANNEAL_START=16500 KF_ANNEAL_TO=6e-4/KF_STEPS=71500 KF_LR=1.0e-3 KF_FLAT_LR=3e-4 KF_ANNEAL_START=26000 KF_ANNEAL_TO=6e-4/" -e "2s/matrix LR 1.8e-3 at 16500 linear to 6e-4 at 76800: unchanged\./matrix LR 1.0e-3 at 26000 linear to 6e-4 at 57200; 150B tokens in all: 71500 steps, stable to 57200, decay 14300./" $F.lr18_96k > $F
bash -n $F && diff $F.lr18_96k $F | grep "^>" | grep -o "KF_STEPS=[0-9]* KF_LR=[^ ]* KF_FLAT_LR=[^ ]* KF_ANNEAL_START=[0-9]* KF_ANNEAL_TO=[^ ]*\|matrix LR.*"; md5sum $F | cut -c1-10
