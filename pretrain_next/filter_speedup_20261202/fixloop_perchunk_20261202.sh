#!/bin/bash
# fixloop_perchunk_20261202.sh (2026-12-02 18:30Z): nemohq_c012 (built 17:4x) was never scanned: reels_decon_junk_loop_v2.sh skips EVERY
# chunk of a domain while any build_reels.py of that domain runs, and lane A builds nemohq back to back (c013 since 17:05) -> c012 starves and
# the flagship launch set can never be complete. Every write of the fix steps stays inside the chunk (parts, CHUNK.json, decon_v2/<c>,
# _removed_v2 sidecars); build_reels writes CHUNK.json once, at the end. So skip only while a build of THIS chunk runs.
# Applied by a graceful restart: stop file -> the running loop finishes its current chunk (wiki_c003) and exits -> relaunch the patched file.
cd /opt/fd1t; F=code/fix_blockers/reels_decon_junk_loop_v2.sh; O=fix_blockers; L=$O/logs/reels_fix_loop.log
export PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv HF_HOME=/opt/hf_home VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv TMPDIR=/opt/tmp
grep -q 'build_reels.py --domain $dom .\*--chunk $c' $F || { cp $F $F.bak_pre_perchunk_20261202
  sed -i 's#pgrep -f "build_reels.py --domain $dom " > /dev/null \&\& continue#pgrep -f "build_reels.py --domain $dom .*--chunk $c( |$)" > /dev/null \&\& continue   \# 12-02 18:30 main: only a build of THIS chunk blocks it (was: any build of the domain -> nemohq_c012 starved)#' $F; }
grep -n 'pgrep -f "build_reels.py' $F | cut -c1-200
touch $O/reels_fix_loop.stop; echo "$(date -u +%FT%TZ) main: graceful restart for per-chunk build check (stop file)" >> $L
while kill -0 913580 2>/dev/null; do sleep 15; done
rm -f $O/reels_fix_loop.stop
setsid nohup bash $F > /dev/null 2>&1 < /dev/null &
echo "$(date -u +%FT%TZ) main: fix loop relaunched (per-chunk build check) pid $!" >> $L
