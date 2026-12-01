#!/bin/bash
# push.sh FILE... : copy files from this dir to the new pod /opt/fd1t/code/fmt_slices/ (base64 over the PTY proxy)
cd "$(dirname "$0")"
for f in "$@"; do ../../../rebuild_newpod/push_pty.sh "$f" /opt/fd1t/code/fmt_slices/$(basename $f); done
