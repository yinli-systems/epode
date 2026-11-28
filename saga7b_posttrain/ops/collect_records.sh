#!/bin/bash
# collect small metadata (configs, mixes, manifests, stats, build scripts, logs) of the Saga data / runs before cleanup
OUT=/opt/saga_loop/records_20261128; mkdir -p $OUT
LIST=$OUT/filelist.txt; : > $LIST
DIRS="/opt/data20t /opt/data22 /opt/data23 /opt/data24 /opt/data26 /opt/data27 /opt/data28 /opt/data30 /opt/data36 /opt/data39 /opt/data40 /opt/data41
/opt/saga_loop /opt/saga_chat /opt/saga_chat_2b_20261125 /opt/saga_data_v2_20261125 /opt/saga_deep_p2 /opt/saga_synthetic_audit_20261126
/opt/keyframe-v12-20261106 /opt/t18ev /opt/evals17 /opt/epode_reasonmix_20261114 /opt/epodebench_research_20261123 /opt/saga_foundation_100b_20261126"
for d in $DIRS; do
  [ -d $d ] || continue
  find $d -xdev -type f -size -8M \( -name "*.json" -o -name "*.env" -o -name "*.sh" -o -name "*.py" -o -name "*.md" -o -name "*.txt" -o -name "*.yaml" -o -name "*.yml" -o -name "*.log" -o -name "*.cfg" -o -name "*.toml" -o -name "*.csv" -o -name "*.tsv" \) \
    -not -path "*/__pycache__/*" -not -path "*venv*" -not -path "*/site-packages/*" -not -path "*/dl/*" -not -path "*/hfx/*" -not -path "*/models/*" 2>/dev/null >> $LIST
done
# also small jsonl manifests / results (not data): rows.jsonl, *manifest*, *stats*, *summary*
for d in $DIRS; do [ -d $d ] && find $d -xdev -type f -size -8M \( -name "*manifest*" -o -name "*stats*" -o -name "*summary*" -o -name "rows.jsonl" -o -name "log.jsonl" \) -not -path "*venv*" 2>/dev/null >> $LIST; done
sort -u $LIST -o $LIST
tar -czf $OUT/saga_meta_20261128.tgz -T $LIST 2>/dev/null
# line counts / sizes of the processed mixes, packs and shards (what existed, how big)
{ echo "## post-training mixes (lines)"; wc -l /opt/saga_chat/data/mix/*.jsonl 2>/dev/null
  echo "## DPO pair files"; find /opt/saga_chat/data/dpo -name "*.jsonl" -exec wc -l {} + 2>/dev/null
  echo "## packs (meta)"; for m in /opt/saga_chat/data/pack_*/meta.json /dev/shm/kdpack/meta.json; do echo "$m: $(head -c 1500 $m)"; done
  echo "## pretraining shard dirs (GB, files)"; for d in /opt/data2*/out/* /opt/data3*/out/* /opt/data4*/out/* /opt/saga_loop/kshards*/* /opt/saga_loop/reels_* /opt/keyframe-v12-20261106/reels /opt/keyframe-v12-20261106/reels_f; do [ -e $d ] && echo "$(timeout 30 du -sx --block-size=1M $d 2>/dev/null | cut -f1)MB $(timeout 30 find $d -xdev -type f 2>/dev/null | wc -l)f $d"; done
} > $OUT/inventory_sizes.txt 2>&1
ls -la $OUT; wc -l $LIST
mkdir -p /workspace/saga_records_20261128 && timeout 600 cp -r $OUT/. /workspace/saga_records_20261128/ && echo COPIED_TO_WORKSPACE; echo COLLECT_DONE
