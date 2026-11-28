#!/usr/bin/env python3
"""Data-quality audit of reel domains before they enter a mix (CPU only, read-only).

For each domain: decode a random sample of documents and report
  * repetition-filter fire rate (quality_next), near-duplicate rate inside the sample (MinHash, neardup_minhash),
  * literal control strings / control ids inside plain-text documents, empty documents, EOT closure of every part,
  * length percentiles (tokens), Chinese share, LaTeX density (maths style), and for chat domains the reply length
    and the END / role grammar,
  * GATE verdict per domain with the thresholds below, and a review file with 8 random documents for a human spot check
    (the rule from the 2026-11-24 loop: read samples every round, not only numbers).
usage: audit_domain_quality.py --tokenizer tok.json --out AUDIT_DIR ROOT/<domain> [ROOT/<domain> ...] [--docs 400]
Exit code 1 when any domain fails its gate.
"""
import argparse, glob, json, os, random, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality_next, neardup_minhash

EOT, END, ROLES = 0, 9, (4, 5, 6)
GATE = dict(repetition=0.05, near_dup=0.05, control_ids_plain=0, empty=0.001)
CHAT_PREFIXES = ('chat', 'ifsyn', 'kqa_chat')


def sample_docs(files, k, rng):
    out = []
    for f in rng.sample(files, min(len(files), 8)):
        a = np.memmap(f, dtype=np.uint16, mode='r')
        e = np.flatnonzero(a == EOT)
        if len(e) < 2:
            continue
        for i in rng.sample(range(len(e) - 1), min(len(e) - 1, k // 4 + 1)):
            out.append(np.asarray(a[e[i] + 1:e[i + 1]]))
    return out[:k]


def audit(root, tok, n, rng, out_dir):
    name = os.path.basename(root.rstrip('/')); chat = name.startswith(CHAT_PREFIXES)
    files = sorted(glob.glob(f'{root}/*.u16'))
    r = dict(domain=name, files=len(files), chat=chat)
    if not files:
        r['verdict'] = 'FAIL: no .u16 files'; return r
    r['parts_closed_by_eot'] = sum(int(np.memmap(f, dtype=np.uint16, mode='r')[-1]) == EOT for f in files) / len(files)
    docs = sample_docs(files, n, rng)
    lens = np.asarray([len(d) for d in docs]) if docs else np.zeros(1)
    texts = [tok.decode(d.tolist(), skip_special_tokens=False) for d in docs]
    r['sampled'] = len(docs); r['empty'] = float(np.mean(lens == 0)) if docs else 1.0
    r['tokens_p10_p50_p90_max'] = [int(np.percentile(lens, q)) for q in (10, 50, 90)] + [int(lens.max())]
    ctrl = [int(np.isin(d, (4, 5, 6, 9)).sum()) for d in docs]
    r['zh_share'] = round(float(np.mean([quality_next._cjk_share(t) > 0.3 for t in texts])), 3) if texts else 0
    r['latex_per_1k_chars'] = round(1000 * sum(len(re.findall(r'\\(frac|begin|left|right|cdot|\[|\])', t)) for t in texts) / max(1, sum(map(len, texts))), 2)
    if chat:
        bad = 0; reply = []
        for d, t in zip(docs, texts):
            ids = d.tolist()
            ok = 5 in ids and END in ids and ids.count(END) == sum(ids.count(x) for x in ROLES)
            bad += not ok
            reply += [len(x) for x in re.findall(r'<\|assistant\|>\n(.*?)<\|reserved_0\|>', t, re.S)]
        r['chat_grammar_bad'] = round(bad / max(1, len(docs)), 4)
        r['reply_chars_p50_p90'] = [int(np.percentile(reply, 50)), int(np.percentile(reply, 90))] if reply else [0, 0]
    else:
        r['control_ids_plain'] = int(sum(ctrl))
        r['repetition'] = round(float(np.mean([bool(quality_next.repetition_reject(t)) for t in texts])), 4) if texts else 0
    r['near_dup'] = round(len(neardup_minhash.find_dups(texts)) / max(1, len(texts)), 4) if texts else 0
    fails = [k for k in ('repetition', 'near_dup', 'empty') if r.get(k, 0) > GATE[k]]
    if not chat and r.get('control_ids_plain', 0) > GATE['control_ids_plain']: fails.append('control_ids_plain')
    if chat and r.get('chat_grammar_bad', 0) > 0: fails.append('chat_grammar_bad')
    if r['parts_closed_by_eot'] < 1: fails.append('parts_not_closed_by_eot (rebuild with build_reels_next.py)')
    r['verdict'] = 'PASS' if not fails else 'FAIL: ' + ', '.join(fails)
    with open(f'{out_dir}/{name}.review.txt', 'w') as f:
        for t in rng.sample(texts, min(8, len(texts))):
            f.write('=' * 100 + '\n' + t[:3000] + '\n')
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('domains', nargs='+'); ap.add_argument('--tokenizer', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--docs', type=int, default=400); ap.add_argument('--seed', type=int, default=3)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer); rng = random.Random(a.seed); os.makedirs(a.out, exist_ok=True)
    rows = [audit(d, tok, a.docs, rng, a.out) for d in a.domains]
    json.dump(rows, open(f'{a.out}/audit.json', 'w'), indent=1, ensure_ascii=False)
    for r in rows:
        print(f"{r['domain']:32s} {r['verdict']}")
    sys.exit(0 if all(r['verdict'] == 'PASS' for r in rows) else 1)


if __name__ == '__main__':
    main()
