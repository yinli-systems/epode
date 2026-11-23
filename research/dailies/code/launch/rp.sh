#!/bin/bash
S="$1"
{ echo 'stty -echo; export PS1= PS2='; echo 'echo "<<<BEGIN>>>"'; cat "$S"; echo; echo 'echo "<<<END>>>"'; echo 'exit'; } | \
ssh -tt -o ConnectTimeout=20 -o ServerAliveInterval=30 ${HOST:-<POD_ID>}@<RUNPOD_PROXY> -i ~/.ssh/id_ed25519 2>&1 | \
tr -d '\r' | sed -E 's/\x1b\[[0-9;?]*[a-zA-Z]//g; s/\x1b\][^\x07]*\x07//g' | sed -n '/^<<<BEGIN>>>/,/^<<<END>>>/p' | sed '1d;$d' | grep -v '^$'
true
