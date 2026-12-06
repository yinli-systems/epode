#!/bin/bash
# math_pipeline2.sh (FLAGSHIP; main 12-06 20:35 Dubai): v1 chunk math_wp_c000 failed chunk_qa (short 0.30 = single arithmetic exercises; lang 0.33 = zh
# docs in an en chunk). Fix: arithmetic as 8-exercise worksheets, ~12% of the batch; zh (Ape210K + zh arithmetic) in its own zh chunk.
# The failed chunk is MOVED out of reels_s1 (not deleted) to staging/failed/. New chunk names (math_en_c000, zh_math_c000) so no stale gate state.
cd /opt/fd1t/raw/math_20261206; L=/opt/tmp/math_pipeline.log; say(){ echo "$(date -u +%T) $*" >> $L; }
NI="nice -n 19 ionice -c3 taskset -c 0-21"; PY=/opt/fd1t/venv/bin/python; export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp
mkdir -p /opt/fd1t/staging/failed
[ -d /opt/fd1t/reels_s1/math_wp_c000 ] && mv /opt/fd1t/reels_s1/math_wp_c000 /opt/fd1t/staging/failed/math_wp_c000_qafail && \
  echo "$(date -u +%FT%TZ) MOVED (not deleted) reels_s1/math_wp_c000 -> staging/failed/math_wp_c000_qafail (chunk_qa FAIL short/lang; never in --mix)" >> /opt/fd1t/DELETION_LOG_main.txt && say "failed chunk moved out of reels_s1"
$NI $PY math_build_v5.py arith >> math_build_v5.log 2>&1 && say "arith v5: $(grep WROTE math_build_v5.log | tr '\n' ' ')" || { say "ARITH_FAIL"; exit 1; }
$NI $PY math_proxy_rows.py >> $L 2>&1 || { say "ROWS_FAIL"; exit 1; }
K="-i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -P ${POD_PORT}"
ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -p ${POD_PORT} root@${POD_IP} "mkdir -p /opt/flag_eval/data_hunt/MATHB2"
scp $K /opt/tmp/MATHB2/rows.u16 root@${POD_IP}:/opt/flag_eval/data_hunt/MATHB2/rows.u16 && scp $K /opt/tmp/MATHB2/CARD.json root@${POD_IP}:/opt/flag_eval/data_hunt/MATHB2/CARD.json && say "MATHB2 rows copied" || say "COPY_FAIL"
cd /opt/fd1t/staging; R=/opt/fd1t/staging/math_raw
G="math batch 12-06 v2: Qwen3-8B agreement MetaMath 96% / OMI-2 GSM 88.5%; Orca + augmented MATH excluded; arithmetic correct by construction (8-exercise worksheets)"
$NI $PY stage_chunk.py math_en_c000 math math_wp "$G; OMI-2 GSM-type (CC-BY-4.0; <=2 shortest solutions, boxed==expected, ill-posed/rounding/prompt-leak problems dropped) + OMI-2 original MATH train (1 sol) + MetaMathQA GSM_* (MIT) + arithmetic en" $R/omi2_gsm.jsonl.zst $R/omi2_mathorig.jsonl.zst $R/metamath_gsm.jsonl.zst $R/arith_en.jsonl.zst > build_math_en.log 2>&1 && say "staged en: $(tail -1 build_math_en.log | cut -c1-300)" || { say "STAGE_EN_FAIL"; exit 1; }
$NI $PY stage_chunk.py zh_math_c000 zh zh_math "$G; Ape210K train zh (MIT; equation re-evaluated == result; calculator chain as steps) + arithmetic zh" $R/ape_zh.jsonl.zst $R/arith_zh.jsonl.zst > build_zh_math.log 2>&1 && say "staged zh: $(tail -1 build_zh_math.log | cut -c1-300)" || { say "STAGE_ZH_FAIL"; exit 1; }
./gates_math.sh math_en_c000 zh_math_c000; say "gates: $(grep -E 'math_en_c000|zh_math_c000' /opt/tmp/gates_math.log | tail -14 | tr '\n' ' ')"; say MATH_PIPELINE2_DONE
