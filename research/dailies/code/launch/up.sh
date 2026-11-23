#!/bin/bash
# up.sh local_file remote_path [extra commands...] -> builds a script that writes file via base64 then runs extras
L="$1"; R="$2"; shift 2
T=$(mktemp)
{ echo "base64 -d > '$R' <<'__B64__'"; base64 -b 76 < "$L" 2>/dev/null || base64 -w 76 < "$L"; echo "__B64__"; echo "md5sum '$R'"; for c in "$@"; do echo "$c"; done; } > "$T"
./rp.sh "$T"; rm -f "$T"
