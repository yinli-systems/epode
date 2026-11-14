#!/bin/bash
# Eval pod: positive control first (the six-step average soup6_21500_26000 through the same scorer: avg8 must match 68.04
# and MMLU 51.02 from the earlier eval), then the live loop over the published two-worker means from step 27,000.
mkdir -p /opt/t18/ctl /opt/t18/ctl_l
ln -sfn /opt/t18/xw23/soup6_21500_26000.f16.pt /opt/t18/ctl/avg_1.f16.pt
[ -s /opt/t18/ctl/avg_1.f16.pt.md5 ] || md5sum /opt/t18/xw23/soup6_21500_26000.f16.pt | cut -c1-32 > /opt/t18/ctl/avg_1.f16.pt.md5
KF_Q=/opt/t18/ctl KF_L=/opt/t18/ctl_l KF_O=/opt/t18/avg8q_ctl KF_ONCE=1 bash /opt/t18/evalpod_avg8.sh 1 1
echo "$(date -u +%T) CONTROL_END $(tail -1 /opt/t18/avg8q_ctl/summary.jsonl 2>/dev/null)"
bash /opt/t18/evalpod_avg8.sh 27000 71000
