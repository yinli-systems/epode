#!/bin/bash
P=2286093
case "$(tr '\0' ' ' < /proc/$P/cmdline 2>/dev/null)" in *enweb_eta.sh*) pkill -P $P; kill $P; echo "$(date -u +%FT%TZ) killed my own stuck status script enweb_eta.sh PID $P (+children)" >> /opt/pretrain_next/dense1b_20261202/KILL_LOG.txt; echo killed;; *) echo "PID $P not enweb_eta; skip";; esac
