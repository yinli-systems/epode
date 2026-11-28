#!/usr/bin/env python3
"""Chat-format slice for mid-training / anneal: render conversations with the SAME token-level template as SFT
(chat_format.render, kind saga7b|verse1b|canto3b) into a reel domain that kf12_reels_next / train_text13_next read.

Why: no Epode base (Note/Verse/Canto, Saga x24q) ever saw its END / role tokens in pretraining (Saga END id 9 kept its
init norm 2.62), so the bases ran to the token cap and copied the prompt. Here every assistant turn ends with END, every
conversation starts with EOT and the part file ends with EOT.

Input: jsonl rows, either {"messages": [{"role", "content"}, ...]} or {"prompt", "response"}; optional "source".
Filters, in order (stats in <out>/<domain>/_report.json):
  * banned sources (KodCode-style explained code cut Saga HumanEval ~36 -> 28; long-LaTeX maths distills cut chat GSM8K)
  * control strings removed from message text (chat_format.clean)
  * assistant reply longer than --max-reply-chars (small models must keep answers short; per-model caps in the recipe)
  * repetition inside a reply (quality_next.repetition_reject) and replies that copy the user turn verbatim
  * optional 13-gram decontamination (--eval-ngrams, the builder's _eval_ngrams.npy)
  * one conversation per normalized first user prompt; when several candidates share a prompt the SHORTEST valid one
    is kept (concise teacher style)
Loss: the trainer computes loss on every token of the reel (as for all mid-training text); the template ids are what
matter here. SFT keeps its own assistant-only mask.

usage: build_chat_reel.py --out REELS_DIR --domain chat_gen_next --tokenizer tok17/bpe65536_r1.json [--kind saga7b]
                          [--max-reply-chars 2000] [--part-tokens 50000000] INPUT.jsonl [...]
"""
import argparse, collections, glob, hashlib, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chat_format as CF
import quality_next

BANNED_SOURCES = ('kodcode', 'kod_', 'code_kod', 'n1code', 'v7_n1code', 'math_worked', 'n1_math', 'n4_math')


def norm_prompt(m):
    u = next((x['content'] for x in m if x['role'] == 'user'), '')
    return hashlib.sha1(' '.join(u.lower().split()).encode()).digest()


def to_messages(r):
    if 'messages' in r:
        m = r['messages']; m = json.loads(m) if isinstance(m, str) else m
        return [dict(role=x['role'], content=x.get('content') or '') for x in m if x.get('role') in ('system', 'user', 'assistant')]
    return [dict(role='user', content=r.get('prompt') or ''), dict(role='assistant', content=r.get('response') or '')]


def check(m, a, stats, ngram_hit):
    if not m or m[-1]['role'] != 'assistant' or not any(x['role'] == 'user' for x in m):
        stats['bad_structure'] += 1; return False
    for x in m:
        x['content'] = CF.clean(x['content']).strip()
        if not x['content']:
            stats['empty_turn'] += 1; return False
    users = [x['content'] for x in m if x['role'] == 'user']
    for x in m:
        if x['role'] != 'assistant':
            continue
        r = x['content']
        if len(r) > a.max_reply_chars:
            stats['too_long'] += 1; return False
        if quality_next.repetition_reject(r):
            stats['repetitive'] += 1; return False
        if any(len(u) >= 80 and u in r for u in users):
            stats['copies_prompt'] += 1; return False
    if ngram_hit is not None and any(ngram_hit(x['content']) for x in m):
        stats['eval_13gram'] += 1; return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+'); ap.add_argument('--out', required=True); ap.add_argument('--domain', required=True)
    ap.add_argument('--tokenizer', required=True); ap.add_argument('--kind', default='saga7b')
    ap.add_argument('--max-reply-chars', type=int, default=2000); ap.add_argument('--max-tokens', type=int, default=16000)
    ap.add_argument('--part-tokens', type=int, default=50_000_000); ap.add_argument('--eval-ngrams', default='')
    ap.add_argument('--seed', type=int, default=11)
    a = ap.parse_args()
    if a.kind in CF.VERSE_LIKE:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
        enc = lambda s: tok.encode(s, add_special_tokens=False).ids if s else []
    else:
        enc = CF.encoder(a.kind)
    ngram_hit = None
    if a.eval_ngrams:
        import build_reels_next as BR                      # same 13-gram index and word hashing as the text builder
        table = np.load(a.eval_ngrams, mmap_mode='r')
        def ngram_hit(t):
            g = BR.ngrams(t)
            if not len(g): return False
            at = np.searchsorted(table, g); at[at == len(table)] = 0
            return bool((table[at] == g).any())
    stats = collections.Counter(); best = {}
    for p in sorted(x for i in a.inputs for x in glob.glob(i)):
        for line in open(p):
            if not line.strip():
                continue
            r = json.loads(line); stats['rows'] += 1
            src = str(r.get('source') or os.path.basename(p)).lower()
            if any(b in src for b in BANNED_SOURCES):
                stats['banned_source'] += 1; continue
            m = to_messages(r)
            if not check(m, a, stats, ngram_hit):
                continue
            k = norm_prompt(m); n = sum(len(x['content']) for x in m if x['role'] == 'assistant')
            if k in best:
                stats['duplicate_prompt'] += 1
                if n >= best[k][0]:
                    continue
            best[k] = (n, m, src)
    rows = list(best.values())
    np.random.default_rng(a.seed).shuffle(rows)
    d = f'{a.out}/{a.domain}'; os.makedirs(d, exist_ok=True)
    part, written, buf, eot = 0, 0, [], CF.EOT_ID[a.kind]
    counts = collections.Counter(); turns = []; src_count = collections.Counter(); reply_chars = []
    def flush():
        nonlocal part, buf
        if not buf: return
        arr = np.concatenate(buf + [np.asarray([eot])]).astype(np.uint16 if a.kind in CF.VERSE_LIKE else np.uint32)
        tmp = f'{d}/.part{part:04d}.partial'; arr.tofile(tmp)
        os.replace(tmp, f'{d}/part{part:04d}.' + ('u16' if a.kind in CF.VERSE_LIKE else 'u32')); part += 1; buf = []
    cur = 0
    for n, m, src in rows:
        ids, _ = CF.render(a.kind, m, enc)
        if len(ids) > a.max_tokens:
            stats['over_max_tokens'] += 1; continue
        buf.append(np.asarray(ids)); cur += len(ids); written += len(ids)
        turns.append(sum(x['role'] == 'assistant' for x in m)); src_count[src[:40]] += 1
        reply_chars += [len(x['content']) for x in m if x['role'] == 'assistant']
        for t in (4, 5, 6, CF.END_ID[a.kind]):
            counts[t] += ids.count(t)
        if cur >= a.part_tokens:
            flush(); cur = 0
    flush()
    rep = dict(domain=a.domain, kind=a.kind, conversations=len(turns), tokens=written + part, parts=part,
               multi_turn_share=round(sum(t > 1 for t in turns) / max(1, len(turns)), 4),
               reply_chars_median=int(np.median(reply_chars)) if reply_chars else 0,
               id_counts={str(k): v for k, v in counts.items()}, filters=dict(stats), sources=src_count.most_common(20))
    json.dump(rep, open(f'{d}/_report.json', 'w'), indent=1, ensure_ascii=False)
    print('CHAT_REEL', json.dumps({k: v for k, v in rep.items() if k != 'sources'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
