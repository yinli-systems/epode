#!/bin/bash
# Eval pod, 2026-11-15: archive every result and log under /opt/t18 before the pod is shut down. Excluded: weights (*.pt,
# *.safetensors; the averages are on /workspace/kf_eval28/soups and avg8q), token shards (*.u16, *.bin; staged on the
# trainers), the API key folder, environments and caches that can be rebuilt (codeenv, factscore venv/data, scicode data,
# mathlibs, HF exports). Output /workspace/kf_eval28/evalpod_results/<tag>.tar.gz plus .md5 and a file list.
T=${1:-$(date -u +%Y%m%d_%H%M)}; W=/workspace/kf_eval28/evalpod_results; mkdir -p $W; cd /opt/t18 || exit 1
tar czf /opt/evalpod_results_$T.tar.gz --exclude='*.pt' --exclude='*.safetensors' --exclude='*.u16' --exclude='*.bin' --exclude='*.h5' \
    --exclude='*.db' --exclude='./secrets' --exclude='./codeenv' --exclude='./factscore/venv' --exclude='./factscore/data' \
    --exclude='./scicode' --exclude='./mathlibs' --exclude='./weak/hf' --exclude='./fm/saga_hf' . 2> /opt/evalpod_results_$T.err
tar tzf /opt/evalpod_results_$T.tar.gz > /opt/evalpod_results_$T.list
tar tzf /opt/evalpod_results_$T.tar.gz | grep -q -e '^./secrets' -e 'deepseek.key' && { echo "KEY IN ARCHIVE: stop"; exit 1; }
m=$(md5sum < /opt/evalpod_results_$T.tar.gz | cut -c1-32)
cp /opt/evalpod_results_$T.tar.gz /opt/evalpod_results_$T.list $W/ && sleep 20
[ "$(md5sum < $W/evalpod_results_$T.tar.gz | cut -c1-32)" = "$m" ] && echo $m > $W/evalpod_results_$T.tar.gz.md5 && rm -f /opt/evalpod_results_$T.tar.gz
echo "ARCHIVE $T $(du -h $W/evalpod_results_$T.tar.gz | cut -f1) files $(wc -l < /opt/evalpod_results_$T.list) md5 $m $( [ -e $W/evalpod_results_$T.tar.gz.md5 ] && echo verified || echo NOT-verified) errs $(grep -vc 'Removing leading' /opt/evalpod_results_$T.err)"
