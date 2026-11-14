#!/usr/bin/env python3
"""Mix v8 repairs of this pod's token reels (2026-11-14, audit 27 = reports/data_audit_v27.md). Reads
/opt/data17/reels65/<domain> (never modified) and writes /opt/data28/out/<base>_v8 (<base> = domain without "_v7") in the
same layout (every document led by EOT = 0, a trailing 0 per file). A file in which nothing changes is linked, not copied.

modes
  moji   stack_edu_top: drop documents with >= 3 U+FFFD (source files in GBK / EUC-KR whose bytes were lost), documents
         whose characters are > 30% binary blocks (base64 / uuencode / hex-dump lines) and documents over 100k tokens
         (SQL / data dumps, a 4.9M-token shell script carrying a uuencoded payload).
  blob   documents of more than 2,048 tokens that are > 30% binary blocks (notebook images, pasted binaries): dropped.
  wiki   wiki13: in table lines, runs of spaces collapsed to one and rules of dashes to three; an identical table line kept
         at most 3 times; a document still compressing below 10% (zlib) afterwards is dropped. Only documents holding a
         table (>= 20 tokens containing '|') are decoded.
  boxed  gen_reason / msol16_r1: the leading instruction line "Solve the following math problem. Make sure to put the
         answer (and only answer) inside \\boxed{}." (and its variants) removed.
  nav    swallow_math_qa: documents compressing below 10% (zlib; forum navigation / menu spam) dropped. Lines are not
         touched: a repeated-line rule also removed legitimate math structure (first build, 2026-11-14).
  decon  documents flagged by data19's 13-token index (Decon65 + decon18 incl. RACE test/validation) are dropped.
Every mode first runs a positive control on synthetic documents (bad ones must change, good ones must not) and stops
if it fails.

usage: KF19_ROOT=/opt/data27 nice -n 19 build28.py <w0|w1> <domain>:<mode> ...
out:   /opt/data28/out/<base>_v8/, /opt/data28/out/_stats_v8_<w>.json, /opt/data28/out/_samples_v8/<base>_<w>.jsonl
"""
import glob, json, os, re, sys, time, zlib, collections
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('RAYON_NUM_THREADS', '1')
import numpy as np
from tokenizers import Tokenizer

ROOT = '/opt/data17/reels65'; OUT = '/opt/data28/out'
TOK = '/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'
PART = 200_000_000
tok = Tokenizer.from_file(TOK)
W = sys.argv[1]; assert W in ('w0', 'w1'), 'first argument: w0 (pod N) or w1 (pod M)'

dec = lambda ids: tok.decode(ids.tolist() if hasattr(ids, 'tolist') else [int(x) for x in ids], skip_special_tokens=False)
def enc(t):
    e = tok.encode(t, add_special_tokens=False).ids
    return None if any(x < 12 for x in e) else np.asarray(e, dtype=np.uint16)   # never create EOT/special ids from text

B64 = re.compile(r'^[ \t"\']*[A-Za-z0-9+/]{60,}={0,2}[",\\n ]*$', re.M)
UU = re.compile(r'^M[\x20-\x60]{59,61}$', re.M)
HEX = re.compile(r'^(?:[0-9a-fA-F]{2}[ ,]?){24,}$|^\s*(?:0x[0-9a-fA-F]{2},\s*){12,}', re.M)
def blob_share(t):
    return sum(len(m.group(0)) for r in (B64, UU, HEX) for m in r.finditer(t)) / max(1, len(t))
def zratio(t):
    b = t.encode('utf-8', 'replace'); return len(zlib.compress(b, 6)) / max(1, len(b))

# ---------- transforms: ids -> (new ids or None to drop, tag) ----------
def t_moji(ids):
    if len(ids) > 100_000: return None, 'drop_over100k'
    t = dec(ids)
    if t.count('\ufffd') >= 3: return None, 'drop_mojibake'
    if len(ids) > 512 and blob_share(t) > 0.3: return None, 'drop_blob'
    return ids, 'plain'

def t_blob(ids):
    if len(ids) <= 2048: return ids, 'plain'
    return (None, 'drop_blob') if blob_share(dec(ids)) > 0.3 else (ids, 'plain')

PIPE = np.asarray(sorted(i for i in range(tok.get_vocab_size()) if '|' in (tok.id_to_token(i) or '')), dtype=np.uint16)
SEP_RULE = re.compile(r'-{4,}'); SPACES = re.compile(r'[ \t]{2,}')
IS_ROW = lambda s: s.startswith('|') and s.count('|') >= 2
IS_SEP = lambda s: bool(re.fullmatch(r'[|\-: ]+', s)) and '-' in s
def wiki_text(t):
    # v2 (2026-11-14): repeats are counted per table, and a header row (the row right before a separator rule) is never
    # removed. v1 counted rows over the whole document and removed headers shared by many tables (per-ward election
    # results, season match tables): 463 of 2,856 tables lost their header in a 6,000-document check.
    lines = t.split('\n'); out, seen = [], collections.Counter()
    for i, line in enumerate(lines):
        s = line.strip()
        if IS_ROW(s):
            line = SEP_RULE.sub('---', SPACES.sub(' ', line.rstrip()))
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ''
            if not IS_SEP(line.strip()) and not (IS_ROW(nxt) and IS_SEP(nxt)):   # data row, not a header or separator
                seen[line] += 1
                if seen[line] > 3: continue
        else:
            seen.clear()                                                      # a new table starts its own count
        out.append(line)
    return '\n'.join(out)
def t_wiki(ids):
    if np.isin(ids, PIPE).sum() < 20: return ids, 'plain'
    t = dec(ids); u = wiki_text(t)
    if len(u) > 3000 and zratio(u) < 0.10: return None, 'drop_degenerate'
    if u == t: return ids, 'plain'
    e = enc(u)
    return (e, 'table_fixed') if e is not None else (None, 'table_unencodable')

BOXED = re.compile(r'^\s*(?:Solve the following (?:math )?problem\.?\s*)?(?:Make sure to )?put (?:the|your) (?:final )?answer(?: \(and only answer\))? inside \\boxed\{\}\.?[ \t]*\n+')
def t_boxed(ids):
    head = dec(ids[:48])
    if 'boxed' not in head: return ids, 'plain'
    t = dec(ids); m = BOXED.match(t)
    if not m: return ids, 'plain'
    e = enc(t[m.end():])
    return (e, 'boxed_line_removed') if e is not None else (None, 'boxed_unencodable')

DELIM = re.compile(r'^[\s$\\\[\](){}|*#\-=_.:;,`~>]*$')
def nav_text(t):
    lines = t.split('\n'); c = collections.Counter(l.strip() for l in lines)
    rep = {l for l, n in c.items() if n >= 3 and 0 < len(l) < 80 and not DELIM.match(l)}
    if not rep: return t
    out, kept = [], set()
    for l in lines:
        s = l.strip()
        if s in rep:
            if s in kept: continue
            kept.add(s)
        out.append(l)
    return '\n'.join(out)
def t_nav(ids):
    # documents only: removing repeated short lines also removed legitimate math structure (\\begin{pmatrix},
    # "Example:", "- **Result:** ..."), so lines are left alone and only degenerate documents (menus, navigation
    # spam: compressing below 10%) are dropped
    t = dec(ids)
    if len(t) > 3000 and zratio(t) < 0.10: return None, 'drop_degenerate'
    return ids, 'plain'

MODES = dict(moji=t_moji, blob=t_blob, wiki=t_wiki, boxed=t_boxed, nav=t_nav)

# ---------- positive controls ----------
def control(mode):
    import base64, binascii
    raw = os.urandom(4000)
    b64 = 'data = """\n' + '\n'.join(base64.b64encode(raw).decode()[i:i + 76] for i in range(0, 5000, 76)) + '\n"""\n'
    uu = 'begin 644 a.bin\n' + ''.join(binascii.b2a_uu(raw[i:i + 45]).decode() for i in range(0, 3600, 45)) + 'end\n'
    code = ''.join(f'def f{i}(x):\n    """Return x scaled by {i}."""\n    return x * {i} + len(str(x))\n\n' for i in range(120))
    import random
    rr = random.Random(5); words = ('river sediment coast plain delta flood season valley rock soil water clay grain mineral layer slope current '
             'ocean tide basin glacier erosion climate rainfall forest root leaf seed animal habitat energy light heat pressure '
             'measure observe record compare predict explain cause effect change pattern system cycle').split()
    prose = ' '.join(' '.join(rr.choice(words) for _ in range(rr.randint(8, 16))).capitalize() + '.' for _ in range(220))
    E = lambda t: np.asarray(tok.encode(t, add_special_tokens=False).ids, dtype=np.uint16)
    checks = []
    if mode == 'moji':
        checks = [(E(code + '// \ufffd\ufffd\ufffd\ufffd \ufffd\ufffd comment\n'), 'drop'), (E(code[:3000] + b64), 'drop'), (E(code[:2000] + uu), 'drop'), (E(code), 'keep'), (E(prose), 'keep')]
    elif mode == 'blob':
        checks = [(E(prose[:1500] + b64 + b64), 'drop'), (E(code), 'keep'), (E(prose * 2), 'keep')]
    elif mode == 'wiki':
        tbl = '| Name' + ' ' * 40 + '| Year' + ' ' * 30 + '|\n|' + '-' * 46 + '|' + '-' * 36 + '|\n' + ''.join(f'| Row {i}' + ' ' * 38 + f'| {1900 + i}' + ' ' * 30 + '|\n' for i in range(30))
        rep = '| John Stewart c. 1337-1406 2nd Earl | King of Scots |\n' * 40
        multi = '# Election\n' + ''.join(f'## Ward {w}\n| Party | Party | Candidate | Votes |\n| --- | --- | --- | --- |\n| | Labour | Name{w} | {100 + w} |\n| | Green | Other{w} | {50 + w} |\n\n' for w in range(8))
        checks = [(E('# T\n' + prose[:600] + '\n\n' + tbl), 'change'), (E('# T\n' + prose[:600] + '\n\n' + rep), 'change'), (E(prose), 'keep'),
                  (E(multi), 'keep')]           # a header shared by eight compact tables stays in every table
    elif mode == 'boxed':
        body = 'Find all real x such that x^2 = 4.\n\nWe have x = 2 or x = -2, so the answer is \\boxed{\\pm 2}.'
        checks = [(E('Solve the following math problem. Make sure to put the answer (and only answer) inside \\boxed{}.\n\n' + body), 'change'),
                  (E(body), 'keep'), (E('The problem says put the answer inside \\boxed{}, so ' + body), 'keep')]
    elif mode == 'nav':
        nav = ''.join(f'## Section {i}\n\n• Reply to all comments\n• Create your own thread\n• Start new discussions\n\n' for i in range(20))
        math = ''.join(f'Step {i}: from {rr.randint(2, 99)}x + {rr.randint(1, 50)} = {rr.randint(100, 999)} we get\n$$\nx = \\frac{{{rr.randint(100, 999)}}}{{{rr.randint(2, 99)}}}\n$$\n' for i in range(60))
        mat = ''.join(f'Example:\nLet\n\\begin{{pmatrix}}\n{rr.randint(1, 9)} & {rr.randint(1, 9)} \\\\ {rr.randint(1, 9)} & {rr.randint(1, 9)}\n\\end{{pmatrix}}\nso the determinant is {rr.randint(-50, 50)}.\n- **Result:** checked.\n' for _ in range(25))
        checks = [(E(prose[:300] + '\n' + nav * 2), 'drop'), (E(math), 'keep'), (E(prose), 'keep'), (E(mat + prose[:2000]), 'keep')]
    ok = True
    for ids, want in checks:
        new, tag = MODES[mode](ids)
        got = 'drop' if new is None else ('keep' if (len(new) == len(ids) and (new == ids).all()) else 'change')
        if (want == 'drop' and got != 'drop') or (want == 'keep' and got != 'keep') or (want == 'change' and got == 'keep'):
            ok = False; print(f'CONTROL FAIL {mode}: want {want} got {got} ({tag})', flush=True)
    print(f'CONTROL {mode}: {"ok" if ok else "FAILED"} ({len(checks)} cases)', flush=True)
    return ok

# ---------- build ----------
def docs_of(a):
    cut = np.flatnonzero(a == 0)
    if not len(cut): return []
    ends = list(cut[1:]) + ([len(a)] if a[-1] != 0 else [])
    return [(int(cut[k]) + 1, int(e)) for k, e in enumerate(ends)]

def build(domain, mode, decon=None):
    base = domain[:-3] if domain.endswith('_v7') else domain
    src = os.path.realpath(f'{ROOT}/{domain}'); dst = f'{OUT}/{base}_v8'
    if os.path.exists(dst) and os.listdir(dst): raise SystemExit(f'{dst} exists and is not empty: remove it first')
    os.makedirs(dst, exist_ok=True)
    files = sorted(glob.glob(f'{src}/*.u16')); st = collections.Counter(); samples = []; t0 = time.time(); fn = MODES.get(mode)
    for path in files:
        a = np.fromfile(path, dtype=np.uint16); docs = docs_of(a); st['files'] += 1
        keep, changed = [], False
        if mode == 'decon':
            ids = [a[s:e].astype(np.uint32) for s, e in docs]; hit = decon.hits(ids) if ids else []
            for (s, e), h in zip(docs, hit):
                st['docs_in'] += 1; st['tokens_in'] += e - s
                if h:
                    changed = True; st['drop_decon'] += 1
                    if sum(1 for x in samples if x['tag'] == 'drop_decon') < 5: samples.append(dict(tag='drop_decon', before=dec(a[s:e])[:900]))
                else: keep.append(a[s:e])
        else:
            for s, e in docs:
                ids = a[s:e]; st['docs_in'] += 1; st['tokens_in'] += len(ids)
                new, tag = fn(ids); st[tag] += 1
                if tag != 'plain':
                    changed = True
                    if sum(1 for x in samples if x['tag'] == tag) < 5:
                        samples.append(dict(tag=tag, before=dec(ids)[:1200], after=dec(new)[:1200] if new is not None else None))
                if new is not None and len(new): keep.append(new)
        name = os.path.basename(path)
        if not changed:
            os.symlink(path, f'{dst}/{name}'); st['files_linked'] += 1; st['tokens_out'] += len(a); continue
        arr = np.concatenate([x for d in keep for x in (np.zeros(1, np.uint16), np.asarray(d, np.uint16))] + [np.zeros(1, np.uint16)]) if keep else np.zeros(1, np.uint16)
        arr.tofile(f'{dst}/{name}.tmp'); os.replace(f'{dst}/{name}.tmp', f'{dst}/{name}')
        st['files_rewritten'] += 1; st['tokens_out'] += len(arr)
    st['seconds'] = round(time.time() - t0)
    os.makedirs(f'{OUT}/_samples_v8', exist_ok=True)
    with open(f'{OUT}/_samples_v8/{base}_{W}.jsonl', 'w') as f:
        for x in samples: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    p = f'{OUT}/_stats_v8_{W}.json'; allst = json.load(open(p)) if os.path.exists(p) else {}
    allst[base] = dict(mode=mode, source=domain, **st); json.dump(allst, open(p + '.tmp', 'w'), indent=1); os.replace(p + '.tmp', p)
    print(f'V8 {domain}:{mode} {dict(st)}', flush=True)

if __name__ == '__main__':
    if sys.argv[2:] == ['control']:
        sys.exit(0 if all([control(m) for m in MODES]) else 1)
    jobs = [a.partition(':')[::2] for a in sys.argv[2:]]
    decon = None
    for m in sorted({m for _, m in jobs}):
        if m == 'decon':
            sys.path[:0] = [p for p in ('/opt/t18', '/opt/keyframe-v12-20261106') if os.path.exists(p + '/data19.py')][:1]; import data19 as D; decon = D.Decon()
            ctl = [l for f in sorted(glob.glob(f'{D.DEC}/decon18/*.txt'))[:6] for l in open(f, errors='ignore').read().splitlines() if len(l) > 200][:40]
            hit = decon.hits([np.asarray(e.ids, dtype=np.uint32) for e in tok.encode_batch(ctl, add_special_tokens=False)])
            ok = hit.mean() > 0.9; print(f'CONTROL decon: {"ok" if ok else "FAILED"} ({hit.mean():.2f} of {len(ctl)} test texts flagged)', flush=True)
        else:
            ok = control(m)
        if not ok: raise SystemExit(f'positive control failed for {m}: nothing built')
    for d, m in jobs: build(d, m, decon)
    print('BUILD28_DONE', flush=True)
