#!/bin/bash
# math_pipeline.sh: after math_build_v4 -> proxy rows -> copy to eval pod (CARD last)
# -> stage chunk math_wp_c000 -> official gates (decon_v2 / junk / compact / move to reels_s1 / heldout keys / chunk_qa). No --mix change here.
cd /opt/fd1t/raw/math_20261206; L=/opt/tmp/math_pipeline.log; say(){ echo "$(date -u +%T) $*" >> $L; }
NI="nice -n 19 ionice -c3 taskset -c 0-21"; PY=/opt/fd1t/venv/bin/python
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp
until grep -qE "MATH_BUILD_DONE|Traceback" math_build_v4.log; do sleep 20; done
grep -q Traceback math_build_v4.log && { say "BUILD_FAIL"; exit 1; }; say "build v4 done: $(grep MATH_BUILD_DONE math_build_v4.log | cut -c1-600)"
$NI $PY math_proxy_rows.py >> $L 2>&1 || { say "ROWS_FAIL"; exit 1; }
K="-i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -P ${POD_PORT}"
ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -p ${POD_PORT} root@${POD_IP} "mkdir -p /opt/flag_eval/data_hunt/MATHB"
scp $K /opt/tmp/MATHB/rows.u16 root@${POD_IP}:/opt/flag_eval/data_hunt/MATHB/rows.u16 && scp $K /opt/tmp/MATHB/CARD.json root@${POD_IP}:/opt/flag_eval/data_hunt/MATHB/CARD.json && say "rows copied to eval pod" || say "COPY_FAIL"
cd /opt/fd1t/staging; R=/opt/fd1t/staging/math_raw
$NI $PY stage_chunk.py math_wp_c000 math math_wp "math batch 12-06: OMI-2 GSM-type (CC-BY-4.0; <=2 shortest solutions/problem, boxed==expected, ill-posed/rounding/prompt-leak problems dropped, agreement>=0.9) + OMI-2 original MATH train problems (1 solution) + MetaMathQA GSM_* (MIT; calc marks stripped) + Ape210K train zh (MIT; equation re-evaluated == result) + generated arithmetic (correct by construction); Qwen3-8B agreement MetaMath 96% / OMI-2 GSM 88.5%; Orca + augmented MATH excluded" $R/omi2_gsm.jsonl.zst $R/omi2_mathorig.jsonl.zst $R/metamath_gsm.jsonl.zst $R/ape_zh.jsonl.zst $R/arith_gen.jsonl.zst > build_math_wp.log 2>&1 && say "staged: $(tail -1 build_math_wp.log | cut -c1-400)" || { say "STAGE_FAIL"; exit 1; }
sed 's#L=/opt/tmp/gates_batch1.log#L=/opt/tmp/gates_math.log#; s#GATES_BATCH1_DONE#GATES_MATH_DONE#' gates_batch1.sh > gates_math.sh; chmod +x gates_math.sh
./gates_math.sh math_wp_c000; say "gates: $(tail -2 /opt/tmp/gates_math.log | tr '\n' ' ')"; say MATH_PIPELINE_DONE
