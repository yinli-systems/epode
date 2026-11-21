#!/bin/bash
# New RTX PRO 6000 eval pod: model + HF dataset cache + lm-eval request cache from /workspace (fast here), md5-checked.
L=/opt/ev/prep.log; mkdir -p /opt/ev /opt/ev41/ckpt /opt/t18; say() { echo "$(date -u +%T) PREP $*" >> $L; }
S=/workspace/kf_eval28/soups/mid41_x14m.f16.pt; D=/opt/ev41/ckpt/x14m.f16.pt
cp $S $D.part && mv $D.part $D && g=$(md5sum $D | cut -c1-32) && [ "$g" = "$(cut -c1-32 $S.md5)" ] && { echo $g > $D.md5; say "x14m ok ${g:0:12}"; } || say "x14m FAIL"
for t in ev41_hf17:/opt ev41_evalcache:/opt/t18; do n=${t%%:*}; d=${t#*:}
  g=$(tee >(tar xf - -C $d) < /workspace/ev41_xfer/$n.tar | md5sum | cut -c1-32); sleep 5
  [ "$g" = "$(cut -c1-32 /workspace/ev41_xfer/$n.tar.md5)" ] && say "$n ok ${g:0:12} $(du -sh $d/${n#ev41_} 2>/dev/null | cut -f1)" || say "$n MD5_BAD $g"
done
say PREP_DONE
