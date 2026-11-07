#!/bin/bash
# Pull domains from /workspace as they are published and link each complete one into reels13.
# A slow source never holds up the rest; mix13.py trims the mix to what is linked.
set -u
R=/opt/keyframe-v12-20261106; W=/workspace/keyframe_v12_20261106/reels13; L=/opt/data13/reels
ALL="wiki13 faq13 tutorial13 dclm13 pdf13 finemath13 infimath13 megamath13 mathsyn13 table13 cosmo13 fwedu13"
mkdir -p "$R/reels13"
for d in code code_doc; do [ -e "$R/reels13/$d" ] || ln -s "$R/reels_f/$d" "$R/reels13/$d"; done
for d in swallow_code swallow_math_qa swallow_math_text edu_zh; do [ -e "$R/reels13/$d" ] || ln -s "$R/reels/$d" "$R/reels13/$d"; done
for pass in $(seq 1 360); do
  left=0
  for d in $ALL; do
    [ -e "$R/reels13/$d" ] && continue
    if [ ! -s "$W/$d.count" ]; then left=1; continue; fi
    mkdir -p "$L/$d"; n=$(cat "$W/$d.count")
    if [ "$(ls "$L/$d" | grep -c '\.u16$')" -lt "$n" ]; then
      ls "$W/$d" | grep '\.u16$' | xargs -P 8 -I{} sh -c "[ -s $L/$d/{} ] || { cp $W/$d/{} $L/$d/{}.part && mv $L/$d/{}.part $L/$d/{}; }"
    fi
    if [ "$(ls "$L/$d" | grep -c '\.u16$')" -ge "$n" ]; then
      ln -s "$L/$d" "$R/reels13/$d"; echo "PULLED $d $(du -sh "$L/$d" | cut -f1) $(date -u +%H:%M:%S)"
    else
      echo "SHORT $d"; left=1
    fi
  done
  [ "$left" = 0 ] && break
  sleep 20
done
echo "ASSEMBLED $(ls "$R/reels13" | wc -l) domains $(date -u +%H:%M:%S)"
