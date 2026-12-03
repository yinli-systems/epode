#!/bin/bash
# hum_get_ufw.sh (FLAGSHIP pod; 2026-12-03 01:40Z): copy the UltraFineWeb EN classifier (2.1 GB) + its tokenizer from our /workspace backup
# (single read stream after a health probe) to /opt/fd1t/ufw_clf, for the FineFineWeb quality gate. Size-checked.
set -u; W=/workspace/flagship_data_1t_20261130/ufw_clf; D=/opt/fd1t/ufw_clf
probe() { local s e; s=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null || return 1; e=$(date +%s%N); [ $(( (e - s) / 1000000 )) -lt 5000 ]; }
until probe; do sleep 60; done
mkdir -p $D/classifiers $D/local_tokenizer
nice -n 19 ionice -c3 rsync -r --size-only --inplace $W/local_tokenizer/ $D/local_tokenizer/
nice -n 19 ionice -c3 rsync --size-only --inplace $W/classifiers/ultra_fineweb_en.bin $D/classifiers/
[ "$(stat -c %s $D/classifiers/ultra_fineweb_en.bin)" = "$(stat -c %s $W/classifiers/ultra_fineweb_en.bin)" ] && echo UFW_EN_OK || echo UFW_EN_SIZE_MISMATCH
