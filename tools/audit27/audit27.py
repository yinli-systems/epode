#!/usr/bin/env python3
"""Read-only audit of the mix v7 (mix7b65_v7.env) on this pod, every stable and decay domain, on randomly sampled whole
documents (EOT to EOT): residual benchmark contamination (data19.Decon 13-gram index on the token ids), exact and
template duplication inside the sample, answer-letter balance, degenerate repetition, chat/assistant residue, markup and
encoding damage, documents cut mid-sentence, tiny and oversized documents, script mix. Writes OUT/stats.json and
OUT/samples.jsonl (6 decoded documents per domain). Single process, low priority.
usage: KF19_ROOT=/opt/data27 nice -n 19 python3 audit27.py [docs per domain]"""
import collections, glob, hashlib, json, os, random, re, sys, time
import numpy as np
sys.path.insert(0, '/opt/keyframe-v12-20261106')
import data19 as D
from tokenizers import Tokenizer
N0 = int(sys.argv[1]) if len(sys.argv) > 1 else 300
ROOT = '/opt/data17/reels65'; MIXF = '/opt/keyframe-v12-20261106/mix7b65_v7.env'; OUT = '/opt/t18/audit27'; os.makedirs(OUT, exist_ok=True)
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'); decon = D.Decon(); rng = random.Random(27)
txt = open(MIXF).read()
mix = lambda k: {a: float(b) for a, b in (x.split('=') for x in re.search(k + r'="([^"]+)"', txt).group(1).split(','))}
ST, DE = mix('KF_MIX'), mix('KF_DECAY_MIX'); doms = sorted(set(ST) | set(DE))
P = dict(
    chat=re.compile(r"(?i)<\|im_(start|end)\|>|\[/?INST\]|<</?SYS>>|^### (Instruction|Response|Input)\b|^(Human|Assistant|USER|ASSISTANT|User|System)\s*:", re.M),
    ai_voice=re.compile(r"(?i)\bas an ai\b|\bi'?m (just )?an ai\b|language model\b.{0,40}\b(cannot|can't|unable)|\bi (cannot|can't|am unable to) (help|assist|provide|fulfill)|i'?m sorry,? but i"),
    special=re.compile(r"<\|[a-z_]+\|>|</?s>|<pad>|<unk>|\[CLS\]|\[SEP\]|<\|endoftext\|>"),
    html=re.compile(r"(?i)</?(div|span|p|br|td|tr|table|li|ul|a|img|script|style)\b[^>]*>|&(nbsp|amp|lt|gt|quot|#\d+);"),
    boiler=re.compile(r"(?i)click here|all rights reserved|cookie policy|subscribe to|sign up for|terms of (use|service)|share this (post|article)|\bread more\b"),
    moji=re.compile(r"�|Ã[\x80-\xbf]|â€|Â\s|ðŸ"),
    placeholder=re.compile(r"(?i)lorem ipsum|\[(insert|your) [a-z ]+\]|\{\{[a-z_ ]+\}\}|TODO:|xxx+"),
    box_prompt=re.compile(r"(?i)return your final (response|answer) within|put your final answer within|\\boxed\{\}"),
    fim=re.compile(r"<\|fim_(prefix|suffix|middle)\|>"),
    url=re.compile(r"https?://\S+"),
)
LET = re.compile(r'(?:Answer|answer|ANSWER|答案)\s*(?:is)?\s*[:：]?\s*\(?([A-J])\)?(?![A-Za-z])')
CJK = re.compile(r'[一-鿿]'); CYR = re.compile(r'[Ѐ-ӿ]'); ARA = re.compile(r'[؀-ۿ]')
END_OK = re.compile(r'[.!?。！？"”’\')\]}>`*:;|\-]\s*$|\n\s*$|^\s*$')

def docs(d, n):
    files = sorted(glob.glob(f'{ROOT}/{d}/*.u16')); sizes = [os.path.getsize(f) // 2 for f in files]
    if not files or not sum(sizes): return [], 0
    out = []
    for _ in range(n * 3):
        if len(out) >= n: break
        fi = rng.choices(range(len(files)), weights=sizes)[0]; sz = sizes[fi]
        mm = np.memmap(files[fi], dtype=np.uint16, mode='r')
        p = rng.randrange(sz); chunk = np.asarray(mm[p:min(sz, p + 40000)])
        z = np.flatnonzero(chunk == 0)
        if not len(z): continue
        a = z[0] + 1; e = z[1] if len(z) > 1 else None
        ids = chunk[a:e] if e is not None else chunk[a:a + 8192]
        out.append((ids.astype(np.uint32), e is None))
    return out, sum(sizes)

# positive control: benchmark test texts from the decon18 lists must be flagged, plain prose must not
ctl = [l for f in sorted(glob.glob(f'{D.DEC}/decon18/*.txt'))[:6] for l in open(f, errors='ignore').read().splitlines() if len(l) > 200][:60]
neg = ['The committee met on Tuesday to review the annual budget and agreed to postpone the vote until next month. ' * 3,
       'Rivers carry sediment downstream, and over thousands of years the deposits build wide, fertile plains near the coast. ' * 3]
enc = lambda ts: [np.asarray(e.ids, dtype=np.uint32) for e in tok.encode_batch(ts, add_special_tokens=False)]
print('CONTROL decon: test texts flagged', round(float(decon.hits(enc(ctl)).mean()), 3), 'of', len(ctl), '| prose flagged', decon.hits(enc(neg)).tolist(), flush=True)
stats = {}; sf = open(f'{OUT}/samples.jsonl', 'w'); t0 = time.time()
for d in doms:
    n = N0 if ST.get(d, 0) + DE.get(d, 0) > 0.002 else max(120, N0 // 2)
    ds, avail = docs(d, n)
    if not ds: stats[d] = dict(error='no documents found'); continue
    ids = [x for x, _ in ds]; texts = tok.decode_batch([x.tolist() for x in ids], skip_special_tokens=False)
    L = np.array([len(x) for x in ids]); hit = decon.hits(ids)
    full = collections.Counter(hashlib.md5(x.tobytes()).hexdigest() for x in ids)
    head = collections.Counter(t[:60] for t in texts)
    letters = collections.Counter(m for t in texts for m in LET.findall(t))
    c = collections.Counter()
    for t, x in zip(texts, ids):
        for k, r in P.items():
            if r.search(t): c[k] += 1
        lines = [l for l in t.split('\n') if l.strip()]
        if len(lines) >= 6 and len(set(lines)) / len(lines) < 0.7: c['dup_lines'] += 1
        if len(x) >= 64:
            g = collections.Counter(tuple(x[i:i + 8]) for i in range(0, len(x) - 8, 4))
            if g and g.most_common(1)[0][1] >= 12: c['degenerate_repeat'] += 1
        if not END_OK.search(t[-3:] if t else ''): c['ends_mid'] += 1
        if t[:1].islower(): c['starts_lower'] += 1
        nch = max(1, len(t))
        if len(CJK.findall(t)) / nch > 0.2: c['cjk'] += 1
        if (len(CYR.findall(t)) + len(ARA.findall(t))) / nch > 0.2: c['other_script'] += 1
    k = len(ds)
    stats[d] = dict(stable=ST.get(d, 0), decay=DE.get(d, 0), avail_tokens=int(avail), n=k,
                    len_median=int(np.median(L)), len_p95=int(np.percentile(L, 95)), tiny_lt32=round(float((L < 32).mean()), 3),
                    over8k_cut=round(sum(1 for _, cut in ds if cut) / k, 3), decon_hit=round(float(hit.mean()), 4),
                    exact_dup=round(1 - len(full) / k, 3), top_head_share=round(head.most_common(1)[0][1] / k, 3),
                    top_head=head.most_common(1)[0][0], letters=dict(letters.most_common()),
                    **{key: round(v / k, 3) for key, v in c.items()})
    for j in rng.sample(range(k), min(6, k)):
        sf.write(json.dumps(dict(domain=d, contaminated=bool(hit[j]), tokens=int(L[j]), text=texts[j][:1800]), ensure_ascii=False) + '\n')
    hits = [texts[j][:600] for j in np.flatnonzero(hit)[:3]]
    for h in hits: sf.write(json.dumps(dict(domain=d, contaminated=True, hit_sample=True, text=h), ensure_ascii=False) + '\n')
    print(d, k, f'{time.time() - t0:.0f}s', flush=True)
json.dump(stats, open(f'{OUT}/stats.json', 'w'), indent=1, ensure_ascii=False)
print('AUDIT27_DONE', len(stats), f'{time.time() - t0:.0f}s', flush=True)
