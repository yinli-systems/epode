#!/bin/bash
# stop_full_build.sh (2026-12-05): stop the outdated full build (problems are being replaced) by exact PID after checking its cmdline.
P=57317
if ps -o command= -p $P | grep -q "build_codegen.py"; then kill $P && echo "$(date -u +%FT%TZ) killed PID $P (build_codegen.py full build, outdated)" | tee -a KILL_LOG.txt; else echo "PID $P is not build_codegen.py; nothing killed"; fi
