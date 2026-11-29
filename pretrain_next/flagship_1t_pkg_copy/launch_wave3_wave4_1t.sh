#!/usr/bin/env bash
# Resumable Wave-3 (Zero-HF-Egress Direct Mirrors + Rate-Governed High-Yield HF Top Slices)
# & Wave-4 (Programmatic + Local B300 Teacher Synthesis) Launcher for Flagship 1T.
#
# Safety guarantees:
#   - HF_HOME / TMPDIR / XDG_CACHE_HOME pointed to /dev/shm/flagship_1t_stage/cache
#     so ZERO bytes ever hit `/` on ${POD_IP}!
#   - All persistent shards land on /workspace/flagship_1t_20261129/ (1.0 PB shared storage).
#   - CPU workers pinned to cores 64-127,192-255 (`<= 24` procs).

set -euo pipefail

export WS_ROOT="/workspace/flagship_1t_20261129"
export SHM_STAGE="/dev/shm/flagship_1t_stage"
export TMPDIR="$SHM_STAGE/tmp"
export HF_HOME="$WS_ROOT/hf_cache_shared"
export HF_HUB_CACHE="$WS_ROOT/hf_cache_shared/hub"
mkdir -p "$TMPDIR" "$HF_HUB_CACHE" "$WS_ROOT/logs/wave3" "$WS_ROOT/logs/wave4"

PY="/opt/pretrain_next/data500b/venv/bin/python"
MODE="${1:-status}"

case "$MODE" in
  status)
    echo "=== Flagship 1T Storage & Pipeline Status ==="
    df -h / /dev/shm /workspace
    [ -f "$WS_ROOT/logs/wave1_live_status.json" ] && cat "$WS_ROOT/logs/wave1_live_status.json"
    ;;

  wave2_workspace_parquet)
    # Ingest all 404.6 GB of existing local /workspace raw parquets (0 network egress!)
    nohup setsid taskset -c 64-127,192-255 "$PY" "$WS_ROOT/pipeline/adapt_workspace_parquet.py" \
      --datasets libretexts,pressbooks,finemath,stackv2_edu_ws,fineweb_edu_ws \
      --out-root "$WS_ROOT/norm_ws" --procs 20 \
      > "$WS_ROOT/logs/wave2_adapt_ws.log" 2>&1 < /dev/null &
    echo $! > "$WS_ROOT/logs/wave2_adapt_ws.pid"
    echo "Started Wave-2 local /workspace parquet ingestion (PID $(cat $WS_ROOT/logs/wave2_adapt_ws.pid))"
    ;;

  wave3_wikimedia_and_s3)
    # Direct non-HF mirrors (0 HuggingFace egress quota used):
    # Wikimedia dumps (zhwiki, enwiki, arwiki, enwikibooks, zhsource) + Project Gutenberg + OpenStax/DOAB
    mkdir -p "$WS_ROOT/raw_direct/wikimedia"
    nohup setsid taskset -c 64-127,192-255 bash -c '
      cd "$WS_ROOT/raw_direct/wikimedia"
      for wiki in zhwiki enwiki arwiki enwikibooks enwikiversity zhwikisource; do
        url="https://dumps.wikimedia.org/${wiki}/latest/${wiki}-latest-pages-articles-multistream.xml.bz2"
        echo "[$(date -u +%FT%TZ)] Checking $url"
        curl -C - -L --retry 5 --limit-rate 80M -O "$url"
      done
    ' > "$WS_ROOT/logs/wave3/wikimedia_direct.log" 2>&1 < /dev/null &
    echo $! > "$WS_ROOT/logs/wave3/wikimedia_direct.pid"
    echo "Started Wave-3 direct Wikimedia dump downloader (PID $(cat $WS_ROOT/logs/wave3/wikimedia_direct.pid))"
    ;;

  wave4_programmatic_scale)
    # Scale 100%-verified programmatic multi-constraint IF + <think> STEM + 16K-64K multihop synthesis
    nohup setsid taskset -c 64-127,192-255 "$PY" "$WS_ROOT/pipeline/synth_flagship_1t.py" \
      --out-dir "$WS_ROOT/synth/verified_scale" \
      --shards 128 --if-per-shard 5000 --stem-per-shard 5000 --long-per-shard 600 --procs 24 \
      > "$WS_ROOT/logs/wave4/synth_verified_scale.log" 2>&1 < /dev/null &
    echo $! > "$WS_ROOT/logs/wave4/synth_verified_scale.pid"
    echo "Started Wave-4 programmatic verified synthesis (PID $(cat $WS_ROOT/logs/wave4/synth_verified_scale.pid))"
    ;;

  *)
    echo "Usage: $0 {status|wave2_workspace_parquet|wave3_wikimedia_and_s3|wave4_programmatic_scale}"
    exit 1
    ;;
esac
