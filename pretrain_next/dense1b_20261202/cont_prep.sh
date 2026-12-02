#!/bin/bash
# cont_prep.sh TAG: data snapshot for a 1B continuation segment. Chunk set = flagship make_mix_1t chunks (launch-fallback) that are compacted +
# verified (fix_blockers/verified/<chunk>.ok) AND whose every source is in audited_sources.txt. Hard-linked into $D/reels_TAG.
# Weights: from now on the 1B uses its OWN domain shares, English-education heavy
# (Prelude-1B: 42.5% FineWeb-Edu + 42.5% DCLM; our 1B had seen ~0.5B FineWeb-Edu vs its ~8.5B), while keeping Chinese / code / maths.
# Missing domains are renormalised away; inside a domain, chunks are weighted by tokens. The flagship-share version is kept as
# cont_prep_flagshipmix_20261202.sh.
D=/opt/pretrain_next/dense1b_20261202; TAG=$1; S=$D/reels_$TAG; cd /opt/fd1t
RAW=$(/opt/fd1t/venv/bin/python code/fix_blockers/make_mix_1t.py reels_s1 --launch-fallback --days-ahead 5 2>/dev/null)
python3 - "$RAW" > $D/mix_$TAG.txt 2> $D/mix_$TAG.shares.txt <<'PY'
import sys, os, re, json, collections
T = dict(fwedu4=.30, fwedu5=.04, dclm=.07, nemohq=.08, web_misc=.01, fpedu=.04, sci=.05, se=.04, wiki=.02, ref_long=.01,
         zh=.11, zh_ref=.01, code_src=.05, code=.04, code_syn=.01, math_web=.04, math_syn=.04,
         chat=.015, fmt_follow=.005, ifcons=.005, concise_reason=.005, synth_vcap=.002, synth_misc=.001, bench_train=.002)
ok_src = set(open('/opt/pretrain_next/dense1b_20261202/audited_sources.txt').read().split())
dom = collections.defaultdict(list)
for x in sys.argv[1].split(','):
    if '=' not in x: continue
    c, w = x.split('=')
    if float(w) <= 0 or not os.path.exists(f'/opt/fd1t/fix_blockers/verified/{c}.ok'): continue
    if not (os.path.exists(f'/opt/fd1t/fix_blockers/qa/{c}.pass') or os.path.exists(f'/opt/fd1t/fix_blockers/qa/{c}.waiver')): continue   # content-quality gate
    j = json.load(open(f'/opt/fd1t/reels_s1/{c}/CHUNK.json')); src = set(j['tokens_by_source'])
    if not src <= ok_src: continue
    d = 'fpedu' if src <= {'finepdfs_edu_en_top35'} else re.sub(r'_c\d+$', '', c)
    dom[d].append((c, j['stats']['tokens']))
share = {d: T.get(d, 0.0) for d in dom}; z = sum(share.values())
out = []
for d, lst in dom.items():
    tot = sum(t for _, t in lst) or 1
    for c, t in lst: out.append((c, share[d] / z * t / tot))
print(','.join(f'{c}={w:.6f}' for c, w in out if w > 0))
print(json.dumps({d: round(share[d] / z, 4) for d in sorted(share, key=lambda k: -share[k])}), file=sys.stderr)
PY
mkdir -p $S
for c in $(tr , "\n" < $D/mix_$TAG.txt | cut -d= -f1); do mkdir -p $S/$c; ln -f reels_s1/$c/part-*.u16 $S/$c/ 2>/dev/null; cp reels_s1/$c/CHUNK.json $S/$c/; done
echo "chunks $(ls $S | wc -l) mix_entries $(tr , '\n' < $D/mix_$TAG.txt | wc -l) shares $(cat $D/mix_$TAG.shares.txt)"
