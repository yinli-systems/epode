#!/bin/bash
# redo_stem.sh (2026-12-02 15:50Z, QA gate finding): 15% of instr_nemo_stem conversations have answer options split one letter per line
# (source defect in nvidia/Nemotron-Post-Training-Dataset-v1 stem). chat_c001 (built 15:33 with them) is rebuilt without them:
#  1. wait until the fix loop has finished chat_c001 (VERIFIED / FAILED) and no chat-group decon / sig / build process runs
#  2. MOVE (never delete) to quarantine/instr_v1_20261202/: chunk chat_c001 + its fix-loop artefacts (verified .ok, dockeys, decon_v2 dir, qa json),
#     the nemo_stem clean / decon text / scan / sig files; back up _used/chat.txt and heldout/chat.jsonl, then drop the instr_* used lines and
#     truncate heldout/chat.jsonl to the chat_c000 lines (every later line came from today's instruction builds, rewritten by the rebuild)
#  3. regenerate instr_nemo_stem with the char_split rule, decon scan + sig (chat), dedup_group chat + build under the chat lock
#  4. QA gate on the new chunk; on PASS put instr_nemo_stem back into the 1B audited_sources
cd /opt/fd1t; source code/env.sh; Q=quarantine/instr_v1_20261202; L=logs/chat_build_20261202.log; say(){ echo "$(date -u +%T) redo_stem: $*" >> $L; }
D=/opt/pretrain_next/dense1b_20261202
say "waiting for the fix loop to finish chat_c001"
until grep -qE "(VERIFIED|FAIL[A-Z_]*) chat_c001" fix_blockers/logs/reels_fix_loop.log; do sleep 20; done
while ps -eo args | grep -v grep | grep -qE "groups chat|domain chat|dedup_group.sh chat|chunks chat_c001"; do sleep 15; done
say "fix loop done with chat_c001: $(grep -E "(VERIFIED|FAIL[A-Z_]*) chat_c001" fix_blockers/logs/reels_fix_loop.log | tail -1)"
mkdir -p $Q/chunks $Q/fixblockers $Q/stem/clean $Q/stem/decon $Q/stem/scan $Q/stem/sig
mv reels_s1/chat_c001 $Q/chunks/chat_c001_with_charsplit
for f in fix_blockers/verified/chat_c001.ok fix_blockers/dockeys/chat_c001.npz fix_blockers/decon_v2/chat_c001 fix_blockers/qa/chat_c001.json; do [ -e $f ] && mv $f $Q/fixblockers/; done
cp reels_s1/_used/chat.txt $Q/chat_used_before_stemredo.txt; grep -v "/chat/instr_" reels_s1/_used/chat.txt > reels_s1/_used/chat.txt.tmp && mv reels_s1/_used/chat.txt.tmp reels_s1/_used/chat.txt
N0=$($PY -c "import json;print(json.load(open('reels_s1/chat_c000/CHUNK.json'))['stats']['val'])")
cp reels_s1/heldout/chat.jsonl $Q/heldout_chat_before_stemredo.jsonl; head -n $N0 $Q/heldout_chat_before_stemredo.jsonl > reels_s1/heldout/chat.jsonl
say "chunk + artefacts moved; used list: $(grep -c /chat/instr_ $Q/chat_used_before_stemredo.txt) instr lines dropped; heldout/chat.jsonl $(wc -l < $Q/heldout_chat_before_stemredo.jsonl) -> $N0 lines"
s=instr_nemo_stem
mv clean/chat/$s $Q/stem/clean/; [ -d decon/text/chat/$s ] && mv decon/text/chat/$s $Q/stem/decon/
ls decon/scan/chat | grep "^chat__${s}__" | while read f; do mv decon/scan/chat/$f $Q/stem/scan/; done
ls dedup/sig | grep "^chat__${s}__" | while read f; do mv dedup/sig/$f $Q/stem/sig/; done
$PY /opt/pretrain_next/instruct_20261202/instruct_to_clean.py --source $s --out clean/chat/$s --adapter nemo_final --lang en --license cc-by-4.0 --max-reply 2000 --max 400000 \
  raw_instruct/nvidia__Nemotron-Post-Training-Dataset-v1/data/stem-*.parquet > logs/instr_${s}_v3.log 2>&1
say "regenerated $s: $(head -c 300 logs/instr_${s}_v3.log)"
nice -n 19 $PY $C/pipeline/decontam.py scan --index decon/master_index13.npz --in-root clean --groups chat --work decon/scan/chat --procs 8 --materialize decon/text >> logs/np_decon_chat.log 2>&1
nice -n 19 $PY $C/pipeline/neardup_join.py sig --clean-root decon/text --work dedup --groups chat --procs 8 >> logs/np_sig_chat.log 2>&1
say "decon + sig done"
exec 9> dedup_g/chat.reels.lock; flock 9
CORES=168-185 bash code/dedup_group.sh chat >> logs/dedup_chat.log 2>&1; say "dedup chat rc=$?"
n=$(ls -d reels_s1/chat_c* | wc -l); chunk=$(printf "chat_c%03d" $n)
nice -n 5 $PY code/build_reels.py --domain chat --chunk $chunk --procs 16 >> logs/reels_chat.log 2>&1
t=$($PY -c "import json;print(json.load(open('reels_s1/$chunk/CHUNK.json'))['stats'].get('tokens',0))" 2>/dev/null || echo 0)
flock -u 9; say "built $chunk tokens $t"
q=$($PY code/fix_blockers/chunk_qa.py $chunk 2>&1 | tail -1); say "QA: $q"
case "$q" in PASS*) grep -qx $s $D/audited_sources.txt || echo $s >> $D/audited_sources.txt; say "$s back in the 1B audited_sources";; *) say "QA did not pass; $s stays out of the 1B";; esac
