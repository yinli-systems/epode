#!/bin/bash
# Prepare the sync 50 / 12 restart on this pod: install the launcher that reads KF_OUTER_EVERY / KF_OUTER_OVERLAP (defaults
# unchanged, so the running supervisor behaves as before) and write run18_v5.sh = run18_v4.sh + those two settings.
cd /opt/keyframe-v12-20261106 || exit 1
cp -p launch_7b.sh launch_7b.sh.pre_sync50; mv launch_7b.sh.new launch_7b.sh; bash -n launch_7b.sh || { mv launch_7b.sh.pre_sync50 launch_7b.sh; echo "LAUNCHER BROKEN: restored"; exit 1; }
sed -e 's/KF_SYNC18=1 KF_WORKER=\$W /KF_SYNC18=1 KF_WORKER=$W KF_OUTER_EVERY=50 KF_OUTER_OVERLAP=12 /' \
    -e '2s/.*/# From step 16500: outer sync every 50 steps, update lands 12 steps later (was 125 \/ 24), so each worker carries 20-70 steps of its own progress instead of 32-157. Mix v4 and the LR schedule are unchanged./' runs17/run18_v4.sh > runs17/run18_v5.sh
bash -n runs17/run18_v5.sh && grep -c "KF_OUTER_EVERY=50 KF_OUTER_OVERLAP=12" runs17/run18_v5.sh
diff <(sed -n '3,$p' runs17/run18_v4.sh) <(sed -n '3,$p' runs17/run18_v5.sh) | cut -c1-160
grep -n "outer-every" launch_7b.sh | cut -c1-140; env KF_OUTER_EVERY=50 KF_OUTER_OVERLAP=12 bash -c 'echo "--outer-every ${KF_OUTER_EVERY:-125} --outer-overlap ${KF_OUTER_OVERLAP:-24}"'; bash -c 'echo "default: --outer-every ${KF_OUTER_EVERY:-125} --outer-overlap ${KF_OUTER_OVERLAP:-24}"'
sed -e 's/run18_v4.sh/run18_v5.sh/g' -e 's/# Start one worker of the 7B run on mix v4 (2026-11-12, step 15500). usage: start_v4.sh/# Start one worker of the 7B run with sync 50 \/ 12 (2026-11-12, step 16500). usage: start_v5.sh/' \
    -e 's/start by hand at step 15500: run18_v5.sh \$W (mix v4: v19, v20 and cleaned benchmark formats added; LR schedule unchanged)/start by hand at step 16500: run18_v5.sh $W (outer sync every 50 steps, overlap 12; mix v4 and LR schedule unchanged)/' -e 's#runs17/run18_v4"#runs17/run18_v5"#' /opt/t18/start_v4.sh > /opt/t18/start_v5.sh
bash -n /opt/t18/start_v5.sh && grep -n "run18\|usage" /opt/t18/start_v5.sh | cut -c1-170
sed -e 's/switch to data mix v4 (approved by the user)/switch to outer sync every 50 steps, overlap 12 (asked for by the user)/' /opt/t18/stop_at.sh > /opt/t18/stop_at2.sh; bash -n /opt/t18/stop_at2.sh && echo STAGE_V5_DONE
