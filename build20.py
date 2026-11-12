#!/usr/bin/env python3
"""v20 data (2026-11-12): natural human dialogue, logic with balanced labels, and clean Chinese, for the 7B stable mix.

Asked for after the step-14500 review: the model continues an answer with invented questions, answers "yes" on 86% of
BoolQ, and the Chinese domains are OCR / navigation heavy. Everything here is human-written (no model-generated answers),
taken from TRAIN splits only, one conversation / item per document, and passes the 13-token decontamination of data19.py.
Each document goes to one worker by the parity of its text hash (w0 / w1), so the two pods never train on the same text.

  dialog   dialog20      two-person conversations: DailyDialog, Topical-Chat (well-rated turns), EmpatheticDialogues
  chat     chat20        question -> human-written answer: OpenAssistant oasst1+2 (best-ranked reply path, en), no_robots,
                         Dolly-15k; conversations that mention being an AI / language model are dropped
  logic    logic20       ProofWriter (open-world, depth >= 1 preferred), FOLIO, MNLI in lm-eval's layout; the labels are
                         balanced exactly (True / False / Unknown, entailment / neutral / contradiction)
  zhwiki   zhwiki20      Chinese Wikipedia 2023-11 in simplified script, cleaned with build19.zh_of
  zhqa     zhqa20        Zhihu answers (long, punctuated, no promotion / links) + OpenAssistant zh conversations
usage: KF19_ROOT=/opt/data20 KF19_TOK=<tokenizer.json> build20.py <name>[,<name>...] [--limit N]
"""
import argparse, collections, glob, gzip, hashlib, json, os, random, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data19 as D

RAW = D.RAW
NAMES = 'Emma Liam Olivia Noah Ava Ethan Sophia Lucas Mia Daniel Anna James Sara David Laura Kevin Maria Tom Julia Mark'.split()
AI = re.compile(r"(?i)\bas an ai\b|language model|open ?assistant|\bchatgpt\b|\bi am an ai\b|\bi'm an ai\b|artificial intelligence assistant|我是.{0,8}(助手|语言模型|人工智能)|作为.{0,6}(人工智能|AI|语言模型)")
URL = re.compile(r'https?://|www\.[a-z]')


def parquet_rows(pattern, columns=None):
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(pattern, recursive=True)):
        for b in pq.ParquetFile(f).iter_batches(batch_size=2048, columns=columns):
            yield from b.to_pylist()


class Writer20:
    """Two data19 writers, one per worker; a document's worker is the parity of its text hash."""
    def __init__(self, domain, decon):
        self.w = []
        for k in (0, 1):
            w = D.Writer.__new__(D.Writer); w.d, w.decon, w.part_tokens = domain, decon, 200_000_000
            w.dir = f'{D.OUT}/w{k}/{domain}'; os.makedirs(w.dir, exist_ok=True); os.makedirs(f'{D.OUT}/_samples', exist_ok=True)
            for f in glob.glob(f'{w.dir}/part_*.u16'): os.remove(f)
            w.buf, w.n_buf, w.part = [], 0, 0; w.st = dict(docs_in=0, contaminated=0, docs=0, tokens=0); w.rng = random.Random(20 + k); w.sample, w.keep, w.pending = 300, [], []
            self.w.append(w)
        self.d = domain

    def add(self, text):
        text = text.strip()
        if text: self.w[hashlib.md5(text.encode()).digest()[0] & 1].add(text)

    def close(self, extra=None):
        out = {}
        for k, w in enumerate(self.w):
            w._flush(); w._part(); out[f'w{k}'] = dict(w.st)
        with open(f'{D.OUT}/_samples/{self.d}.jsonl', 'w') as f:
            for w in self.w:
                for t in w.keep: f.write(json.dumps({'text': t}, ensure_ascii=False) + '\n')
        p = f'{D.OUT}/_stats20.json'; allst = json.load(open(p)) if os.path.exists(p) else {}
        allst[self.d] = dict(out, **(extra or {})); json.dump(allst, open(p + '.tmp', 'w'), indent=1, ensure_ascii=False); os.replace(p + '.tmp', p)
        print(f'DOMAIN {self.d}: {allst[self.d]}', flush=True)


def clean(s):
    s = (s or '').replace('\r\n', '\n').replace('\r', '\n').replace(' ', ' ').replace('_comma_', ',')
    return re.sub(r'[ \t]+', ' ', re.sub(r'\n{3,}', '\n\n', s)).strip()


def detok(s):
    """DailyDialog is stored tokenized ("Say , Jim , how about ... ? ", "I ' m"): put the punctuation back."""
    s = clean(s)
    s = re.sub(r"(\w) ' (s|m|re|ve|ll|d|t)\b", r"\1'\2", s); s = re.sub(r"(\w) ’ (s|m|re|ve|ll|d|t)\b", r"\1'\2", s)
    s = re.sub(r'\s+([,.!?;:%])', r'\1', s); s = re.sub(r'\$ (\d)', r'$\1', s); s = re.sub(r'\( ', '(', s); s = re.sub(r' \)', ')', s)
    s = re.sub(r"(\d) : (\d)", r'\1:\2', s); s = re.sub(r" ' ([^']{1,80}) ' ", r" '\1' ", s)
    return s.strip()


def speakers(rng):
    r = rng.random()
    if r < .45: return tuple(rng.sample(NAMES, 2))
    if r < .70: return ('A', 'B')
    if r < .85: return ('Person 1', 'Person 2')
    return ('Speaker 1', 'Speaker 2')


def transcript(turns, labels):
    return '\n'.join(f'{labels[i % 2]}: {t}' for i, t in enumerate(turns))


def ok_text(t, lo=2, hi=1200):
    return lo <= len(t) <= hi and not URL.search(t)


# ------------------------------------------------------------------ dialog20: two people talking
def b_dialog(a, decon):
    rng = random.Random(2001); w = Writer20('dialog20', decon); st = collections.Counter()
    cur, did = [], None
    def flush():
        if len(cur) >= 4 and all(ok_text(t) for t in cur) and not any(AI.search(t) for t in cur):
            w.add(transcript(cur, speakers(rng))); st['dailydialog'] += 1
    for r in parquet_rows(f'{RAW}/dailydialog_b/data/train-*.parquet'):
        if r['dialog_id'] != did: flush(); cur, did = [], r['dialog_id']
        cur.append(detok(r['utterance']))
        if a.limit and st['dailydialog'] >= a.limit: break
    flush()
    for i, l in enumerate(open(f'{RAW}/topical_chat/train.jsonl')):
        if a.limit and i >= a.limit: break
        try: _, c = json.loads(l)
        except Exception: continue
        ms = c.get('content') or []
        turns = [clean(m.get('message')) for m in ms]; bad = sum(m.get('turn_rating') in ('Poor', 'Not Good') for m in ms)
        if len(turns) < 10 or bad > 0.1 * len(turns) or not all(ok_text(t) for t in turns) or len({m.get('agent') for m in ms}) != 2: st['topical_dropped'] += 1; continue
        if any(ms[k].get('agent') == ms[k + 1].get('agent') for k in range(len(ms) - 1)): st['topical_dropped'] += 1; continue      # strict alternation only
        w.add(transcript(turns, speakers(rng))); st['topical'] += 1
    for i, r in enumerate(parquet_rows(f'{RAW}/empathetic/data/train-*.parquet')):
        if a.limit and i >= a.limit: break
        cv = r.get('conversations') or []; turns = [clean(m['content']) for m in cv]
        if len(turns) < 4 or any(cv[k]['role'] == cv[k + 1]['role'] for k in range(len(cv) - 1)) or not all(ok_text(t) for t in turns): st['empathetic_dropped'] += 1; continue
        w.add(transcript(turns, speakers(rng))); st['empathetic'] += 1
    w.close(dict(st))


# ------------------------------------------------------------------ chat20: question -> human-written answer
BADLAB = ('spam', 'not_appropriate', 'hate_speech', 'sexual_content', 'toxicity', 'violence', 'pii', 'fails_task', 'lang_mismatch')


def good_msg(m):
    if m.get('deleted') or m.get('synthetic') or m.get('review_result') is False: return False
    lab = m.get('labels') or {}
    if any((lab.get(k) or {}).get('value', 0) >= 0.3 for k in BADLAB): return False
    if m['role'] == 'assistant' and (lab.get('quality') or {}).get('value', 1) < 0.6: return False
    e = m.get('emojis') or {}
    if e.get('red_flag') or e.get('-1', 0) > e.get('+1', 0): return False
    return True


def oasst_paths(langs):
    """Best-ranked reply path of every finished tree (oasst2 contains oasst1; trees are de-duplicated by id)."""
    seen = set()
    for f in (f'{RAW}/oasst2/2023-11-05_oasst2_ready.trees.jsonl.gz', f'{RAW}/oasst1/2023-04-12_oasst_ready.trees.jsonl.gz'):
        with gzip.open(f, 'rt') as fh:
            for l in fh:
                t = json.loads(l); tid = t['message_tree_id']
                if tid in seen or t['prompt'].get('lang') not in langs: continue
                seen.add(tid); node = t['prompt']; path = []
                while node and good_msg(node):
                    path.append((node['role'], clean(node['text'])))
                    kids = [k for k in node.get('replies') or [] if good_msg(k)]
                    if not kids: break
                    node = min(kids, key=lambda k: (k.get('rank') is None, k.get('rank') or 0, -((k.get('labels') or {}).get('quality') or {}).get('value', 0)))
                while path and path[-1][0] != 'assistant': path.pop()
                if len(path) >= 2: yield path


def chat_text(path, rng, zh=False):
    if any(AI.search(t) for _, t in path): return None
    if any(r == 'assistant' and len(t) < 40 for r, t in path) or sum(len(t) for _, t in path) > 12000: return None
    if len(path) == 2 and rng.random() < .5:
        return (f'问：{path[0][1]}\n答：{path[1][1]}' if zh else f'Question: {path[0][1]}\nAnswer: {path[1][1]}')
    lab = {'prompter': '用户' if zh else 'User', 'assistant': '回答' if zh else 'Assistant', 'user': '用户' if zh else 'User'}
    sep = '：' if zh else ': '
    return '\n\n'.join(f'{lab[r]}{sep}{t}' for r, t in path)


def b_chat(a, decon):
    rng = random.Random(2002); w = Writer20('chat20', decon); st = collections.Counter()
    for i, p in enumerate(oasst_paths({'en'})):
        if a.limit and i >= a.limit: break
        t = chat_text(p, rng); st['oasst_en' if t else 'oasst_en_dropped'] += 1
        if t: w.add(t)
    for i, r in enumerate(parquet_rows(f'{RAW}/no_robots/data/train-*.parquet')):
        if a.limit and i >= a.limit: break
        p = [(m['role'], clean(m['content'])) for m in r['messages'] if m['role'] in ('user', 'assistant')]
        t = chat_text(p, rng) if len(p) >= 2 and p[0][0] == 'user' and p[-1][0] == 'assistant' else None; st['no_robots' if t else 'no_robots_dropped'] += 1
        if t: w.add(t)
    for i, l in enumerate(open(f'{RAW}/dolly15k/databricks-dolly-15k.jsonl')):
        if a.limit and i >= a.limit: break
        r = json.loads(l); q, c, ans = clean(r['instruction']), clean(r.get('context')), clean(r['response'])
        c = re.sub(r'\[\d+\]', '', c)                                              # Wikipedia citation marks in the pasted contexts
        if len(ans) < 20 or AI.search(ans) or URL.search(ans): st['dolly_dropped'] += 1; continue
        w.add((c + '\n\n' if c else '') + f'Question: {q}\nAnswer: {ans}'); st['dolly'] += 1
    w.close(dict(st))


# ------------------------------------------------------------------ logic20: balanced labels
def b_logic(a, decon):
    rng = random.Random(2003); w = Writer20('logic20', decon); st = collections.Counter()
    # ProofWriter: statement True / False / Unknown under an open-world theory. Deeper questions first, labels exactly balanced.
    by = collections.defaultdict(list)
    for i, r in enumerate(parquet_rows(f'{RAW}/proofwriter/data/train-*.parquet', columns=['theory', 'question', 'answer', 'QDep', 'config'])):
        if a.limit and i >= 20 * a.limit: break
        if r['answer'] in ('True', 'False', 'Unknown') and r['QDep'] is not None: by[(r['answer'], min(int(r['QDep']), 5))].append((r['theory'], r['question']))
    per = a.limit or 30000
    for ans in ('True', 'False', 'Unknown'):
        pool = []
        for d in (5, 4, 3, 2, 1, 0):                                                # Unknown has no proof depth: it sits in depth 0
            x = by[(ans, d)]; rng.shuffle(x); pool += x[:max(0, per - len(pool))] if d else x[:max(0, per - len(pool))]
        by[ans] = pool[:per]
    n = min(len(by[k]) for k in ('True', 'False', 'Unknown'))
    items = [(th, q, ans) for ans in ('True', 'False', 'Unknown') for th, q in by[ans][:n]]; rng.shuffle(items)
    for th, q, ans in items:
        facts = '\n'.join(s.strip() + '.' for s in th.split('. ') if s.strip()).replace('..', '.')
        w.add(f'{facts}\n\nBased only on the statements above, is the following true, false, or unknown?\n{q}\nAnswer: {ans}'); st['proofwriter_' + ans] += 1
    # FOLIO: human-written first-order-logic stories
    fol = [json.loads(l) for l in open(f'{RAW}/folio/folio_v2_train.jsonl')]
    fb = collections.defaultdict(list)
    for r in fol: fb[r['label']].append(r)
    n = min(len(v) for v in fb.values())
    for lab, rs in fb.items():
        rng.shuffle(rs)
        for r in rs[:n]:
            w.add(f"Premises:\n{clean(r['premises'])}\n\nConclusion: {clean(r['conclusion'])}\nIs the conclusion true, false, or uncertain?\nAnswer: {lab}"); st['folio_' + lab] += 1
    # MNLI (train) in lm-eval's layout, labels exactly balanced, genres mixed
    LAB = {0: 'True', 1: 'Neither', 2: 'False'}; mb = collections.defaultdict(list)
    for i, r in enumerate(parquet_rows(f'{RAW}/mnli/data/train-*.parquet', columns=['premise', 'hypothesis', 'label'])):
        if a.limit and i >= 50 * a.limit: break
        p, h = clean(r['premise']), clean(r['hypothesis'])
        if r['label'] in LAB and 20 <= len(p) <= 600 and 8 <= len(h) <= 300: mb[r['label']].append((p, h))
    n = min(a.limit or 50000, min(len(v) for v in mb.values())); items = []
    for lab, rs in mb.items():
        rng.shuffle(rs); items += [(p, h, LAB[lab]) for p, h in rs[:n]]
    rng.shuffle(items)
    for p, h, lab in items:
        w.add(f"{p}\nQuestion: {h}{'' if h.endswith('.') else '.'} True, False or Neither?\nAnswer: {lab}"); st['mnli_' + lab] += 1
    w.close(dict(st))


# ------------------------------------------------------------------ Chinese
ZH = re.compile(r'[一-鿿]')
# Wikipedia text dumps drop templates and leave holes ("在西班牙语称作，在法语称作", empty quotes): such lines are removed
ZH_HOLE2 = re.compile(r'(称作|叫做|写作|读作|拼作|译作|译为|称为|名为|称之为|简称为?|又称为?|亦称为?|即为|分别为|分别是)[，。；]|[或和与及][。；]|[，、]\s*[和或与及]\s*[，。；、]|“”|「」|《》|‘’|""|（）|\(\)|：[，。；]')
PROMO = re.compile(r'公众号|微信|vx|加我|私信|点赞|关注我|关注一下|收藏|转载|淘宝|链接|二维码|优惠|下单|购买链接|图片|视频|原文|编辑于|广告|！！！|\?\?\?|哈哈哈哈|谢邀|泻药|利益相关|匿名用户')


def b_zhwiki(a, decon):
    import opencc, build19 as B
    cc = opencc.OpenCC('t2s'); w = Writer20('zhwiki20', decon); st = collections.Counter()
    for i, r in enumerate(parquet_rows(f'{RAW}/zhwiki/20231101.zh/train-*.parquet', columns=['title', 'text'])):
        if a.limit and i >= a.limit: break
        text = re.sub(r'[（(][，,；;、\s]*[）)]', '', cc.convert((r['text'] or '').strip()))        # brackets emptied by stripped templates: "（，）"
        text = '\n'.join(l for l in text.split('\n') if not ZH_HOLE2.search(l))
        t = B.zh_of(text); st['in'] += 1
        if not t or len(ZH.findall(t)) < 0.5 * len(t): st['dropped'] += 1; continue
        title = cc.convert(r['title'] or '').strip()
        w.add(t if t.startswith(title) else f'{title}\n\n{t}'); st['kept'] += 1
    w.close(dict(st))


def b_zhqa(a, decon):
    rng = random.Random(2005); w = Writer20('zhqa20', decon); st = collections.Counter()
    for i, r in enumerate(parquet_rows(f'{RAW}/zhihu_kol/data/train-*.parquet', columns=['INSTRUCTION', 'RESPONSE'])):
        if a.limit and i >= a.limit: break
        q, ans = clean(r['INSTRUCTION']), clean(r['RESPONSE']); st['zhihu_in'] += 1
        n = len(ans); zh = len(ZH.findall(ans))
        if not (400 <= n <= 3500) or zh < 0.7 * n or ans.count('。') < 4 or URL.search(ans) or PROMO.search(ans) or PROMO.search(q) or AI.search(ans): st['zhihu_dropped'] += 1; continue
        if len(re.findall(r'[,.?!]', ans)) > 0.15 * len(re.findall(r'[，。？！,.?!]', ans)): st['zhihu_ascii_punct'] += 1; continue      # mostly Chinese punctuation only
        if not q.endswith(('？', '?')) or len(q) < 6: st['zhihu_dropped'] += 1; continue
        w.add(f'{q}\n\n{ans}' if rng.random() < .6 else f'问题：{q}\n回答：{ans}'); st['zhihu'] += 1
    for i, p in enumerate(oasst_paths({'zh'})):
        t = chat_text(p, rng, zh=True); st['oasst_zh' if t else 'oasst_zh_dropped'] += 1
        if t: w.add(t)
    w.close(dict(st))


BUILD = dict(dialog=b_dialog, chat=b_chat, logic=b_logic, zhwiki=b_zhwiki, zhqa=b_zhqa)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('names'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); decon = D.Decon()
    for n in a.names.split(','):
        print('BUILD20', n, flush=True); BUILD[n](a, decon)
    print('BUILD20_DONE', a.names, flush=True)
