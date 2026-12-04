#!/bin/bash
# pack_setup.sh.
# Packs the single-B300 LOSSLESS training setup into one tar.zst and copies it, with README_zh.md and launch_lossless_4M.sh, to
# /workspace/00_SINGLE_B300_LOSSLESS_SETUP_20261204/ ("00_" prefix: listed first under /workspace). /workspace rules: health probe first,
# one writer from this pod, 3 files only (no small-file storm), sizes checked after the copy.
set -u; S=/opt/ab100_20261203/pack; T=$S/SINGLE_B300_LOSSLESS_setup_20261204; rm -rf $S; mkdir -p $T
E=/opt/extreme_1gpu_20261203
mkdir -p $T/extreme_1gpu_20261203; for d in code configs results logs; do rsync -a --exclude __pycache__ $E/$d $T/extreme_1gpu_20261203/; done
rsync -a --exclude pack /opt/ab100_20261203/ $T/ab100_precision_test_20261203/
cp /opt/ab100_20261203/launch_lossless_4M.sh /opt/ab100_20261203/README_zh.md $T/
# environment the 1-GPU path imports (PYTHONPATH of run_1gpu.sh + release env + deps scripts): source/config files only, plus a full sha256
# manifest of every file in those trees (binaries included) so a restored environment can be checked against this one.
DEPS="/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner /opt/pretrain_next/epic15a19_20261129/code /opt/pretrain_next/code
/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1 /opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1
/opt/pretrain_next/epic_quack_tilemap_20261129/prepared/v1 /opt/pretrain_next/epic_transpose_clc_combo_20261129/prepared/v1
/opt/pretrain_next/epic_owner_cache_20261129/versions/v4 /opt/pretrain_next/epic_kernel_20261129 /opt/pretrain_next/epic_validation_20261129
/opt/b300-deepopt-20261120-0830/releases/final24_v3 /opt/pretrain_next/deps/dg_env.sh /opt/pretrain_next/deps/te_env.sh /opt/pretrain_next/deps/DeepGEMM.commit"
find $DEPS -type f \( -name '*.py' -o -name '*.sh' -o -name '*.env' -o -name '*.json' -o -name '*.diff' -o -name '*.md' -o -name '*.txt' -o -name '*.commit' -o -name '*.yaml' \) \
  -size -5M -not -path '*/__pycache__/*' 2>/dev/null | sort > $S/deps_src.list
tar -cf - -T $S/deps_src.list 2>/dev/null | zstd -q -19 -o $T/deps_source_snapshot.tar.zst
find $DEPS /opt/pretrain_next/deps/te_overlay -type f -not -path '*/__pycache__/*' 2>/dev/null | sort | xargs -d '\n' sha256sum > $T/deps_full_sha256_manifest.txt
(cd $T && find . -type f -not -name SHA256SUMS | sort | xargs -d '\n' sha256sum > SHA256SUMS)
tar -C $S -cf - SINGLE_B300_LOSSLESS_setup_20261204 | zstd -q -19 -o $S/SINGLE_B300_LOSSLESS_setup_20261204.tar.zst
ls -la $S/*.tar.zst; echo "deps src files: $(wc -l < $S/deps_src.list), manifest lines: $(wc -l < $T/deps_full_sha256_manifest.txt)"
# ---- copy to /workspace (3 files) ----
t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md >/dev/null 2>&1; ms=$(( ($(date +%s%N)-t0)/1000000 )); echo "probe ${ms} ms"
[ $ms -gt 3000 ] && { echo "PROBE_SLOW - not writing"; exit 1; }
W=/workspace/00_SINGLE_B300_LOSSLESS_SETUP_20261204; mkdir -p $W
for f in $S/SINGLE_B300_LOSSLESS_setup_20261204.tar.zst /opt/ab100_20261203/README_zh.md /opt/ab100_20261203/launch_lossless_4M.sh; do
  timeout 300 cp $f $W/ && echo "copied $(basename $f) $(stat -c %s $f) -> $(stat -c %s $W/$(basename $f))"
done
echo PACK_DONE
