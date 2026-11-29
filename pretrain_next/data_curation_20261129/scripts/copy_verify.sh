#!/bin/bash
# copy_verify.sh PLAN.tsv  -- PLAN lines: <src_abs_path>\t<dst_rel_path under curated root>
# Copies each file with up to 5 retries, then verifies size (all) + sha256 (files >= 64 MiB: both sides re-read).
# Writes copy_log.tsv: status src dst size sha256. Never deletes or modifies sources.
ROOT=/workspace/epode_data_curated_20261129
LOG=/opt/pretrain_next/data_curation_20261129/copy_log.tsv
one() {
  src="$1"; dst="$ROOT/$2"; mkdir -p "$(dirname "$dst")"
  ssz=$(stat -c %s "$src")
  for i in 1 2 3 4 5; do
    if [ -f "$dst" ] && [ "$(stat -c %s "$dst")" = "$ssz" ]; then break; fi
    cp -f "$src" "$dst.part" && mv -f "$dst.part" "$dst" && break
    sleep $((i*10))
  done
  dsz=$(stat -c %s "$dst" 2>/dev/null || echo -1)
  if [ "$dsz" != "$ssz" ]; then printf 'FAIL_SIZE\t%s\t%s\t%s\t-\n' "$src" "$2" "$ssz"; return; fi
  if [ "$ssz" -ge 67108864 ]; then
    a=$(sha256sum "$src" | cut -c1-64); b=$(sha256sum "$dst" | cut -c1-64)
    if [ "$a" != "$b" ]; then
      cp -f "$src" "$dst.part" && mv -f "$dst.part" "$dst"; b=$(sha256sum "$dst" | cut -c1-64)
      [ "$a" != "$b" ] && { printf 'FAIL_SHA\t%s\t%s\t%s\t%s\n' "$src" "$2" "$ssz" "$a"; return; }
    fi
    printf 'OK\t%s\t%s\t%s\t%s\n' "$src" "$2" "$ssz" "$a"
  else
    printf 'OK\t%s\t%s\t%s\t%s\n' "$src" "$2" "$ssz" "$(sha256sum "$dst" | cut -c1-64)"
  fi
}
export -f one; export ROOT
while IFS=$'\t' read -r s d; do printf '%s\0%s\0' "$s" "$d"; done < "$1" | xargs -0 -n2 -P 8 bash -c 'one "$0" "$1"' >> "$LOG"
echo COPY_DONE
