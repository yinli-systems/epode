#!/usr/bin/env python3
"""Mix v7 repairs of this pod's token reels (2026-11-14). Reads /opt/data17/reels65/<domain> (never modified) and writes
/opt/data26/out/<domain>_v7 in the same layout (every document led by EOT = 0, a trailing 0 per file).

modes
  fim        stack_edu_top: ~48% of its documents hold FIM-permuted code as literal text, in two layouts
             (<|fim_prefix|>P<|fim_suffix|>S<|fim_middle|>M and <|fim_suffix|>S<|fim_prefix|>P<|fim_middle|>M).
             Restored to P+M+S and re-encoded; other arrangements are split into their marker-free pieces.
  refusal    tulu_sft: drop documents that contain a canned refusal ("I'm sorry, but I can't help ...").
  hellaswag  b17_hellaswag_c: lm-eval's preprocessing (" [title]" -> ". ", other [..] markers removed).
  medletter  b17_medmcqa_*: remove the rationale's own answer letter ("Ans. is 'c' i.e.,"), which comes from the
             original option order and disagrees with the reshuffled key in most items.
  ptb        phys23: undo Penn-Treebank spacing (" n't", " 's", " ,", " .").
  residue    gen_reason: drop the leading prompt line "Return your final response within \\boxed{}.".
  block      only drop the contamination-blocklisted documents.
Every mode also drops this pod's blocklisted documents of the domain (decon18_blocklist*.json, document number as in
decon_scan18.py). In block mode, files without a blocklisted document are linked, not copied.

usage: nice -n 19 build26.py <w0|w1> <domain>[:mode] ...
out:   /opt/data26/out/<domain>_v7/, /opt/data26/out/_stats_v7_<w>.json, /opt/data26/out/_samples_v7/<domain>.jsonl
"""
import ast, glob, json, os, re, sys, time, collections
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('RAYON_NUM_THREADS', '1')
import numpy as np
from tokenizers import Tokenizer

ROOT = '/opt/data17/reels65'; OUT = '/opt/data26/out'
TOK = '/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'
PART = 200_000_000
tok = Tokenizer.from_file(TOK)
W = sys.argv[1]; assert W in ('w0', 'w1'), 'first argument: w0 (pod N) or w1 (pod M)'
BL = json.load(open('/opt/data17/decon18_blocklist.json' if W == 'w1' else '/opt/data17/decon18_blocklist_w0.json'))
BLOCK = collections.defaultdict(set)
for d, f, k in BL: BLOCK[(d, f)].add(int(k))

dec = lambda ids: tok.decode(ids.tolist() if hasattr(ids, 'tolist') else [int(x) for x in ids], skip_special_tokens=False)
def enc(t):
    e = tok.encode(t, add_special_tokens=False).ids
    return None if any(x < 12 for x in e) else np.asarray(e, dtype=np.uint16)   # never create EOT/special ids from text


def docs_of(path):
    """Yields (doc_number, start, end) exactly as decon_scan18.py numbers documents: number = zeros at or before."""
    a = np.fromfile(path, dtype=np.uint16)
    cut = np.flatnonzero(a == 0)
    if not len(cut): return a, []
    ends = list(cut[1:]) + ([len(a)] if a[-1] != 0 else [])
    return a, [(k + 1, int(cut[k]) + 1, int(e)) for k, e in enumerate(ends)]


class Writer:
    def __init__(self, d):
        self.dir = d; os.makedirs(d, exist_ok=True); self.buf, self.n, self.part = [], 0, 0
    def add(self, ids):
        self.buf.append(np.zeros(1, np.uint16)); self.buf.append(np.asarray(ids, dtype=np.uint16)); self.n += len(ids) + 1
        if self.n >= PART: self.flush()
    def flush(self):
        if not self.buf: return
        arr = np.concatenate(self.buf + [np.zeros(1, np.uint16)]); p = f'{self.dir}/part_{self.part:04d}.u16'
        arr.tofile(p + '.tmp'); os.replace(p + '.tmp', p); self.part += 1; self.buf, self.n = [], 0


# ---------- transforms: return (new_ids or None to drop, tag) ----------
FIM_RE = re.compile(r'<\|fim_(prefix|suffix|middle)\|>')
def t_fim(ids):
    """Text level (a marker can share a token with the next character, e.g. '|>#'). Two layouts occur, both one FIM
    sample per document: PSM <|fim_prefix|>P<|fim_suffix|>S<|fim_middle|>M and suffix-first SPM
    <|fim_suffix|>S<|fim_prefix|>P<|fim_middle|>M; both are restored to P+M+S. Any other arrangement: every
    marker-free piece of at least 32 characters becomes its own document (each piece is contiguous original text)."""
    if not (ids == 2780).any(): return ids, 'plain'                   # 'fim' token absent: no marker
    t = dec(ids); parts = FIM_RE.split(t)
    if len(parts) == 1: return ids, 'plain'
    head, labels, texts = parts[0], parts[1::2], parts[2::2]
    if labels in (['prefix', 'suffix', 'middle'], ['suffix', 'prefix', 'middle']):
        d = dict(zip(labels, texts)); e = enc(head + d['prefix'] + d['middle'] + d['suffix'])
        return (e, 'fim_psm' if labels[0] == 'prefix' else 'fim_spm') if e is not None else (None, 'fim_unencodable')
    pieces = [enc(x) for x in [head] + texts if len(x.strip()) >= 32]
    pieces = [x for x in pieces if x is not None and len(x)]
    return (pieces, 'fim_split') if pieces else (None, 'fim_empty')

REFUSE = re.compile(r"(?i)(i'?m sorry,? but i (?:can(?:no|')t|am unable|won'?t|am not able)|\bi (?:can(?:no|')t|cannot|am unable to|won'?t be able to|am not able to) (?:help|assist|provide|fulfill|comply|create|generate|write|support|engage|do that)|\bas an ai(?: language model)?,? i\b|\bi must (?:decline|refuse)\b)")
def t_refusal(ids):
    return (None, 'refusal') if REFUSE.search(dec(ids)) else (ids, 'plain')

def hs_text(t):
    out = []
    for line in t.split('\n'):
        line = line.replace(' [title]', '. '); line = re.sub(r'\[.*?\]', '', line); line = line.replace('  ', ' ')
        out.append(line.rstrip())
    return '\n'.join(out)
# the rationale's letter only ("Ans. is 'c' i.e.,", "Ans. d", "Ans: b"), lower-case as MedMCQA writes it; never the
# "Answer: D" key line, which starts with "Answer" and uses an upper-case letter
MEDL = re.compile(r"\bAns\b\.?\s*(?:is\s*)?[:\-]?\s*'?\(?[a-d]\)?'?(?=[\s,.;:)]|$)\s*(?:i\.\s?e\.?\s*,?|ie\.?\s*,?|[-:])?\s*")
def ptb_text(t):
    t = re.sub(r"(\w) n't\b", r"\1n't", t); t = re.sub(r" '(s|re|ve|ll|d|m)\b", r"'\1", t)
    t = re.sub(r" ([,.;:!?%])", r"\1", t); t = t.replace('( ', '(').replace(' )', ')')
    return t
def text_mode(fn, tag):
    def f(ids):
        t = dec(ids); u = fn(t)
        if u == t: return ids, 'plain'
        e = enc(u)
        return (e, tag) if e is not None else (None, tag + '_unencodable')
    return f
RES = np.asarray([10596, 701, 2254, 2129, 1826, 358, 3592, 122, 6018], np.uint16)
RES_T = 'Return your final response within \\boxed{}.'
def t_residue(ids):
    if len(ids) > 9 and (ids[:9] == RES).all():
        rest = ids[9:]
        while len(rest) and not dec(rest[:1]).strip(): rest = rest[1:]
        return rest, 'residue_cut'
    if dec(ids[:12]).startswith('Return your final response'):
        t = dec(ids)
        if t.startswith(RES_T):
            e = enc(t[len(RES_T):].lstrip())
            return (e, 'residue_reenc') if e is not None else (None, 'residue_unencodable')
    return ids, 'plain'

MODES = dict(fim=t_fim, refusal=t_refusal, hellaswag=text_mode(hs_text, 'hellaswag'),
             medletter=text_mode(lambda t: MEDL.sub('', t), 'medletter'), ptb=text_mode(ptb_text, 'ptb'), residue=t_residue)


def build(domain, mode):
    src = os.path.realpath(f'{ROOT}/{domain}'); dst = f'{OUT}/{domain}_v7'
    if os.path.exists(dst) and os.listdir(dst): raise SystemExit(f'{dst} exists and is not empty: remove it first')
    os.makedirs(dst, exist_ok=True)
    files = sorted(glob.glob(f'{src}/*.u16'))
    if mode.startswith('block') and mode[5:].isdigit():               # blockN: only the first N files (a domain the run
        files = files[:int(mode[5:])]; mode = 'block'                  # uses a few percent of; keeps the rewrite small)
    st = collections.Counter(); samples = []; t0 = time.time(); fn = MODES.get(mode)
    wr = Writer(dst) if fn else None
    parse = collections.Counter()
    for path in files:
        base = os.path.basename(path); blocked = BLOCK.get((domain, base), set())
        if not fn:                                                     # block mode
            n = os.path.getsize(path) // 2; st['tokens_in'] += n
            if not blocked:                                            # clean file: link
                os.symlink(path, f'{dst}/{base}'); st['files_linked'] += 1; st['tokens_out'] += n; continue
            a = np.fromfile(path, dtype=np.uint16); cut = np.flatnonzero(a == 0); drop = np.zeros(len(a), bool)
            for k in blocked:                                          # doc k = a[cut[k-1]+1 : cut[k]]; drop its EOT too
                if 1 <= k <= len(cut):
                    e = int(cut[k]) if k < len(cut) else len(a); drop[int(cut[k - 1]):e] = True; st['drop_blocklist'] += 1
            arr = a[~drop]
            if not len(arr) or arr[-1] != 0: arr = np.concatenate([arr, np.zeros(1, np.uint16)])
            arr.tofile(f'{dst}/{base}.tmp'); os.replace(f'{dst}/{base}.tmp', f'{dst}/{base}')
            st['files_rewritten'] += 1; st['tokens_out'] += len(arr); continue
        a, docs = docs_of(path); st['files_read'] += 1
        for num, s, e in docs:
            ids = a[s:e]; st['docs_in'] += 1; st['tokens_in'] += len(ids)
            if num in blocked: st['drop_blocklist'] += 1; continue
            new, tag = fn(ids); st[tag] += 1
            if mode == 'fim' and tag in ('fim_psm', 'fim_spm') and parse['n'] < 400:
                after = dec(new)
                if '\ndef ' in after and ':\n' in after:             # Python files: does the text parse?
                    parse['n'] += 1
                    for k, t in (('fim_order', FIM_RE.sub('', dec(ids))), ('restored', after)):
                        try: ast.parse(t); parse[k] += 1
                        except Exception: pass
            if new is None: continue
            outs = new if isinstance(new, list) else [new]
            if tag != 'plain' and sum(1 for x in samples if x['tag'] == tag) < 3:
                samples.append(dict(tag=tag, before=dec(ids)[:1200], after=' ||| '.join(dec(x)[:600] for x in outs)[:1200]))
            for x in outs:
                if len(x): wr.add(x); st['docs_out'] += 1; st['tokens_out'] += len(x)
    if wr: wr.flush()
    if parse['n']: st['python_parse_fim_order'] = round(parse['fim_order'] / parse['n'], 3); st['python_parse_restored'] = round(parse['restored'] / parse['n'], 3); st['python_checked'] = parse['n']
    st['seconds'] = round(time.time() - t0)
    os.makedirs(f'{OUT}/_samples_v7', exist_ok=True)
    with open(f'{OUT}/_samples_v7/{domain}_{W}.jsonl', 'w') as f:
        for x in samples: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    p = f'{OUT}/_stats_v7_{W}.json'; allst = json.load(open(p)) if os.path.exists(p) else {}
    allst[domain] = dict(mode=mode, **st); json.dump(allst, open(p + '.tmp', 'w'), indent=1); os.replace(p + '.tmp', p)
    print(f'V7 {domain}:{mode} {dict(st)}', flush=True)


if __name__ == '__main__':
    for arg in sys.argv[2:]:
        d, _, m = arg.partition(':'); build(d, m or 'block')
    print('BUILD26_DONE', flush=True)
