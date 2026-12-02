#!/bin/bash
# test every en_ref clean/decon .zst that the post loop still needs (no .cdone / not yet signed) and list corrupted ones
cd /opt/fd1t
for f in clean/en_ref/*/*.zst decon/text/en_ref/*/*.zst; do
  [ -f "$f" ] || continue
  timeout 300 zstd -tq "$f" 2>/dev/null || echo "BAD $(stat -c %s "$f") $(date -u -r "$f" +%m-%dT%H:%M) $f"
done
echo SCAN_DONE
