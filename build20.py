#!/usr/bin/env python3
"""v20 data (2026-11-12): natural human dialogue, logic with balanced labels, and clean Chinese, for the 7B stable mix.

Asked for after the step-14500 review: the model continues an answer with invented questions, answers "yes" on 86% of
BoolQ, and the Chinese domains are OCR / navigation heavy. Everything here is human-written (no model-generated answers),
taken from TRAIN splits only, one conversation / item per document, and passes the 13-token decontamination of data19.py.
Each document goes to one worker by the parity of its text hash (w0 / w1), so the two pods never train on the same text.

  dialog   dialog20      two-person conversations: DailyDialog, Topical-Chat (well-rated turns), EmpatheticDialogues
  chat     chat20        question -> human-written answer: OpenAssistant oasst1+2 (best-ranked reply path, en, quality >= 0.75
                         from >= 2 raters), no_robots; no AI self-reference, placeholders or links. Dolly-15k is left out
  logic    logic20       ProofWriter (open-world, depth >= 1 preferred), FOLIO, MNLI in lm-eval's layout; the labels are
                         balanced exactly (True / False / Unknown, entailment / neutral / contradiction)
  zhwiki   zhwiki20      Chinese Wikipedia 2023-11 in simplified script, cleaned with build19.zh_of
  zhqa     zhqa20        Zhihu answers + OpenAssistant zh. NOT USED: the review found web residue, fan talk and factual errors in 36 of 40
  talk     talk20        larger sources of real conversation: MediaSum (NPR / CNN interview transcripts with speaker names),
                         SAMSum (messenger chats), DialogSum (minus its DailyDialog part), Cornell movie conversations
  zhtalk   zhtalk20      Chinese: NaturalConv and KdConv two-person conversations, COIG-CQIA answers written by people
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


def tidy_turn(s):
    """Crowd-typed turns: glued sentences ("miss.Should"), a space before punctuation, a quote typed for an apostrophe ("I " m")."""
    s = re.sub(r"\b(\w+) [\"'] ?(s|m|t|ll|re|ve|d)\b", r"\1'\2", clean(s))
    s = re.sub(r'(\w) ([,;!?])(?=\s|$)', r'\1\2', s); s = re.sub(r'(\w) \.(?=\s|$)', r'\1.', s)
    s = re.sub(r'([a-z]{2})([.!?])([A-Z][a-z])', r'\1\2 \3', s)
    return re.sub(r' {2,}', ' ', s).strip()


PLACEHOLDER = re.compile(r'\[[A-Z][^\]\n]{2,40}\]')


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
        cur.append(tidy_turn(detok(r['utterance'])))
        if a.limit and st['dailydialog'] >= a.limit: break
    flush()
    for i, l in enumerate(open(f'{RAW}/topical_chat/train.jsonl')):
        if a.limit and i >= a.limit: break
        try: _, c = json.loads(l)
        except Exception: continue
        ms = c.get('content') or []
        turns = [tidy_turn(m.get('message')) for m in ms]; bad = sum(m.get('turn_rating') in ('Poor', 'Not Good') for m in ms)
        if len(turns) < 10 or bad > 0.1 * len(turns) or not all(ok_text(t) for t in turns) or len({m.get('agent') for m in ms}) != 2: st['topical_dropped'] += 1; continue
        if any(ms[k].get('agent') == ms[k + 1].get('agent') for k in range(len(ms) - 1)): st['topical_dropped'] += 1; continue      # strict alternation only
        w.add(transcript(turns, speakers(rng))); st['topical'] += 1
    for i, r in enumerate(parquet_rows(f'{RAW}/empathetic/data/train-*.parquet')):
        if a.limit and i >= a.limit: break
        cv = r.get('conversations') or []; turns = [tidy_turn(m['content']) for m in cv]
        if len(turns) == 4 and (turns[-1].endswith('?') or rng.random() < .5): st['empathetic_short'] += 1; continue      # 4-turn exchanges: half kept, none ending on a question
        if len(turns) < 4 or any(cv[k]['role'] == cv[k + 1]['role'] for k in range(len(cv) - 1)) or not all(ok_text(t) for t in turns): st['empathetic_dropped'] += 1; continue
        w.add(transcript(turns, speakers(rng))); st['empathetic'] += 1
    w.close(dict(st))


# ------------------------------------------------------------------ chat20: question -> human-written answer
BADLAB = ('spam', 'not_appropriate', 'hate_speech', 'sexual_content', 'toxicity', 'violence', 'pii', 'fails_task', 'lang_mismatch')


def good_msg(m):
    if m.get('deleted') or m.get('synthetic') or m.get('review_result') is False: return False
    lab = m.get('labels') or {}
    if any((lab.get(k) or {}).get('value', 0) >= 0.3 for k in BADLAB): return False
    if m['role'] == 'assistant' and ((lab.get('quality') or {}).get('value', 0) < 0.75 or (lab.get('quality') or {}).get('count', 0) < 2): return False      # rated by >= 2 people, quality >= 0.75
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
    if any(AI.search(t) or PLACEHOLDER.search(t) or URL.search(t) for _, t in path): return None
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
    # Dolly-15k is left out: its crowd-written answers carry factual errors (review_dialog_chat.md: 6 of 15 sampled)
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
        if r['label'] in LAB and 20 <= len(p) <= 600 and 8 <= len(h) <= 300 and not h.rstrip().endswith('?') and p[:1].isupper() and h[:1].isupper() and p.rstrip()[-1:] in '.!"' : mb[r['label']].append((p, h))
    n = min(a.limit or 12000, min(len(v) for v in mb.values())); items = []      # MNLI labels are noisy (review: 3 wrong + 5 doubtful in 39), so it stays a small share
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


KANA = re.compile(r'[぀-ヿ]')
ZH_EMPTY = re.compile(r'[（(][\s，,、：:；;·/]*[）)]|[（(][^（）()]{0,8}[:：]\s*[）)]|〈\s*〉|《\s*》|“\s*”|「\s*」|『\s*』|‘\s*’|\[\s*\]|//')
ZH_HOLE3 = re.compile(r'(称作|叫做|写作|读作|拼作|译作|译为|称为|名为|称之为|简称为?|又称为?|亦称为?|别称|俗称|原名|本名|又名|即为|分别为|分别是|坐标为|面积为|人口为|高度为|长度为|全长为?|约为|设有|位于|等于|赤经|赤纬|经度为?|纬度为?|海拔为?|编号为?|代码为?|以表示|表示为)[，。；、]'
                      r'|[或和与及][。；]|[，、]\s*[和或与及]\s*[，。；、]|[，、：]\s*[。；]|：\s*$|[^。！？”）》」…]\s*$')
ZH_MARK = re.compile(r'^\s*[*|=#!:;]|\||c/w|^(分类|参见|参看|外部链接|参考文献|注释|脚注)[:：]?')
ZHE = re.compile(r'(标志|随|伴随|显示|意味|代表|象征|存在|保持|沿|接|跟|朝|向|看|对|带|拿|穿|说|笑|站|坐|走|等|活|顺|趁|靠|凭|围绕|面临|面对|怀|抱|拥|有|写|挂|放|留|藏|住|守|领|背|靠|睡|躺|望|盯|试|忙|急|跑|哭|想|听|念|记|靠|隔|冒|顶|踏|踩|握|提|举|抬|开|关|亮|闪|飘|流|刮|下|刻|印|画)著(?![作名称者述书录])')
CJK = r'一-鿿'
PUNCT = [(re.compile(rf'(?<=[{CJK}”）》]),(?=[{CJK}“（《])'), '，'), (re.compile(rf'(?<=[{CJK}”）》]);(?=[{CJK}“（《])'), '；'), (re.compile(rf'(?<=[{CJK}”）》]):(?=[{CJK}“（《])'), '：'),
         (re.compile(rf'(?<=[{CJK}”）》])\?'), '？'), (re.compile(rf'(?<=[{CJK}”）》])!'), '！'), (re.compile(rf'(?<=[{CJK}])\((?=[{CJK}])'), '（'), (re.compile(rf'(?<=[{CJK}])\)'), '）')]


def zh_line(l):
    """One paragraph of a Chinese Wikipedia article after conversion: brackets emptied by templates removed, corner quotes and
    ASCII punctuation between Chinese characters normalised; None when the line still has a hole, markup or Japanese kana."""
    l = ZH_EMPTY.sub('', l.strip()); l = l.replace('「', '“').replace('」', '”').replace('『', '‘').replace('』', '’')
    l = ZHE.sub(lambda m: m.group(0)[:-1] + '着', l).replace('冈位', '岗位')
    for rx, to in PUNCT: l = rx.sub(to, l)
    l = re.sub(r'\s{2,}', ' ', l).strip()
    if not l: return None
    if len(l) < 25 and not re.search(r'[。！？；，]', l): return l if not ZH_MARK.search(l) and not KANA.search(l) else None       # a heading
    if ZH_MARK.search(l) or KANA.search(l) or ZH_HOLE2.search(l) or ZH_HOLE3.search(l): return None
    return l


def b_zhwiki(a, decon):
    import opencc, build19 as B
    cc = opencc.OpenCC('tw2sp'); w = Writer20('zhwiki20', decon); st = collections.Counter()      # traditional -> simplified with mainland wording
    for i, r in enumerate(parquet_rows(f'{RAW}/zhwiki/20231101.zh/train-*.parquet', columns=['title', 'text'])):
        if a.limit and i >= a.limit: break
        st['in'] += 1; raw = [x for x in cc.convert((r['text'] or '').strip()).split('\n') if x.strip()]
        lines = [zh_line(x) for x in raw]; kept = [x for x in lines if x]
        body = sum(1 for x in raw if len(x) >= 25)
        if not kept or sum(1 for x in kept if len(x) >= 25) < 0.7 * max(1, body): st['too_many_damaged_lines'] += 1; continue      # more than 30% of the paragraphs were damaged
        t = B.zh_of('\n'.join(kept), lo=400)
        if not t or len(ZH.findall(t)) < 0.6 * len(t) or t.count('。') < 4: st['dropped'] += 1; continue
        ls = t.split('\n')
        while ls and (len(ls[-1]) < 25 or ls[-1][-1] not in '。！？”）'): ls.pop()                  # end at a full sentence, not at a heading
        t = '\n'.join(ls)
        if len(t) < 400: st['dropped'] += 1; continue
        title = cc.convert(r['title'] or '').strip()
        if KANA.search(title) or not title: st['dropped'] += 1; continue
        w.add(f'{title}\n\n{t}'); st['kept'] += 1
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


# ------------------------------------------------------------------ talk20: larger sources of real conversation
import csv, io, zipfile
RUDE = re.compile(r"(?i)\b(fuck|shit|bitch|cunt|nigg|fag|whore|slut|rape|cock|dick|pussy|asshole|bastard|goddamn)\w*")
STAGE = re.compile(r'\((SOUNDBITE|LAUGHTER|APPLAUSE|CROSSTALK|MUSIC|COMMERCIAL BREAK|BEGIN VIDEO|END VIDEO|BEGIN AUDIO|END AUDIO|voice-over|on camera|through translator)[^)]*\)', re.I)


def speaker_name(sp):
    """'FARAI CHIDEYA, host' -> 'Farai Chideya'; None when it is not a person's name (UNIDENTIFIED MALE, ANNOUNCER ...)."""
    n = re.sub(r'\(.*?\)', '', sp.split(',')[0]).strip()
    if not n or len(n) > 32 or re.search(r'(?i)unidentified|announcer|voice|crowd|audience|group|narrator|reporter|caller|male|female|speaker|clip|video|\d', n): return None
    return ' '.join(w.capitalize() if w.isupper() else w for w in n.split())


def b_talk(a, decon):
    rng = random.Random(2006); w = Writer20('talk20', decon); st = collections.Counter(); seen = set()
    # MediaSum: one interview per document, cut at a turn boundary near 9,000 characters
    with zipfile.ZipFile(f'{RAW}/mediasum/train_data.zip') as z, z.open('train_data.txt') as fh:
        raw = io.TextIOWrapper(fh, encoding='utf-8', errors='ignore')
        first = raw.read(1); raw.seek(0)
        rows = (json.loads(l) for l in raw if l.strip()) if first == '{' else iter(json.load(raw))
        for i, r in enumerate(rows):
            if a.limit and i >= a.limit: break
            if not str(r.get('id', '')).startswith('NPR'): continue                 # NPR only: the CNN part is mostly partisan panel talk
            st['mediasum_in'] += 1; utt, sp = r.get('utt') or [], r.get('speaker') or []
            if len(utt) != len(sp) or len(utt) < 6: st['mediasum_dropped'] += 1; continue
            names = [speaker_name(x) for x in sp]
            if len({n for n in names if n}) < 2 or sum(n is None for n in names) > 0.15 * len(names): st['mediasum_dropped'] += 1; continue
            out, n, last = [], 0, None
            for nm, u in zip(names, utt):
                u = clean(STAGE.sub('', u))
                if nm is None: last = None; continue                                # unnamed voices are skipped
                if len(u) < 2: continue                                             # an emptied stage direction
                if nm == last: out[-1] += ' ' + u                                   # the same speaker continues
                else: out.append(f'{nm}: {u}')
                last = nm; n += len(u)
                if n >= 9000: break
            text = '\n'.join(out)
            if len(out) < 6 or n < 1200 or RUDE.search(text) or URL.search(text): st['mediasum_dropped'] += 1; continue
            w.add(text); st['mediasum'] += 1
    # SAMSum messenger chats (names are part of the data)
    for i, r in enumerate(csv.DictReader(open(f'{RAW}/samsum/train.csv', encoding='utf-8'))):
        if a.limit and i >= a.limit: break
        d = clean((r.get('dialogue') or '').replace('\r', ''))
        if d.count('\n') < 3 or RUDE.search(d) or URL.search(d) or '<file' in d or '<photo' in d or '<link' in d: st['samsum_dropped'] += 1; continue
        w.add(d); st['samsum'] += 1
    # DialogSum (its DailyDialog part is already in dialog20: skipped by the first two turns)
    dd = set()
    cur, did = [], None
    for r in parquet_rows(f'{RAW}/dailydialog_b/data/*.parquet'):
        if r['dialog_id'] != did:
            if cur: dd.add(re.sub(r'\W+', '', ' '.join(cur[:2]).lower())[:80])
            cur, did = [], r['dialog_id']
        cur.append(detok(r['utterance']))
    for i, r in enumerate(csv.DictReader(open(f'{RAW}/dialogsum/train.csv', encoding='utf-8'))):
        if a.limit and i >= a.limit: break
        turns = [re.sub(r'^#Person\d#:\s*', '', l).strip() for l in (r.get('dialogue') or '').split('\n') if l.strip()]
        who = re.findall(r'(?m)^#Person(\d)#:', r.get('dialogue') or '')
        key = re.sub(r'\W+', '', ' '.join(turns[:2]).lower())[:80]
        if key in dd or len(turns) < 4 or len(who) != len(turns) or any(who[k] == who[k + 1] for k in range(len(who) - 1)) or set(who) - {'1', '2'} or RUDE.search(' '.join(turns)): st['dialogsum_dropped'] += 1; continue
        w.add(transcript([clean(t) for t in turns], speakers(rng))); st['dialogsum'] += 1
    # Cornell movie conversations: character names as speakers
    lines = {}
    for l in open(f'{RAW}/cornell/movie_lines.txt', encoding='iso-8859-1'):
        f = l.rstrip('\n').split(' +++$+++ ')
        if len(f) == 5: lines[f[0]] = (f[3].strip(), clean(f[4]))
    for i, l in enumerate(open(f'{RAW}/cornell/movie_conversations.txt', encoding='iso-8859-1')):
        if a.limit and i >= a.limit: break
        ids = re.findall(r"L\d+", l.split(' +++$+++ ')[-1]); tu = [lines[x] for x in ids if x in lines]
        text = ' '.join(t for _, t in tu)
        if len(tu) < 5 or len(tu) != len(ids) or RUDE.search(text) or any(not t or len(t) > 600 for _, t in tu) or len({n for n, _ in tu}) != 2 or '<' in text: st['cornell_dropped'] += 1; continue
        w.add('\n'.join(f"{' '.join(x.capitalize() for x in n.split())}: {t}" for n, t in tu)); st['cornell'] += 1
    w.close(dict(st))


# Rules from the second review (reports/audit20/v20/review2_zh.md)
ZH_PROMPTY = re.compile(r'^(请|你是一[名个]|我正在写|帮我|为.{0,60}写一篇|写一[篇段])|写一篇详细|帮我把|请详细|请你扮演|请用.{1,12}回答|你能详细介绍')
ZH_LEFT = re.compile(r'如题|感谢[~！!]|谢邀|图片|https?://|www\.|\[\d+\]|不成功不收费|标题文字|咨询.{0,6}电话|QQ|微信|\*\*|(?m)^\s*#{1,6}\s|(?m)^>{1,}\s|\d．\d')
ZH_VULGAR = re.compile(r'牛逼|傻逼|他妈|操你|卧槽|尼玛|屁')
ZH_MED = re.compile(r'确诊|根治|包治|百分百|一定能治'); ZH_MEDCTX = re.compile(r'病|药|治疗')
ZH_PRIVATE = re.compile(r'怀孕|抑郁症|自杀|出轨|离婚|去世|一孕傻|绯闻|分手|劈腿')
ZH_POLIT = re.compile(r'无产阶级|帝国主义|地主阶级|中国共产党的领导|习近平|毛泽东思想|台独|法轮')


def zh_bad(text, talk=False):
    if ZH_LEFT.search(text) or ZH_VULGAR.search(text) or ZH_POLIT.search(text) or (ZH_MED.search(text) and ZH_MEDCTX.search(text)): return True
    if talk and ZH_PRIVATE.search(text): return True
    if len(re.findall(r'[\u4e00-\u9fff][,.;:!?](?=[\u4e00-\u9fff])', text)) >= 3: return True          # ASCII punctuation inside Chinese text
    return False


def zh_speakers(rng):
    r = rng.random()
    return ('甲', '乙') if r < .4 else ('A', 'B') if r < .7 else tuple(rng.sample(['小明', '小红', '小李', '小王', '小张', '小刘', '小陈', '小杨'], 2))


def b_zhtalk(a, decon):
    rng = random.Random(2007); w = Writer20('zhtalk20', decon); st = collections.Counter()
    train = set(open(f'{RAW}/naturalconv/train.txt').read().split())
    for i, r in enumerate(json.load(open(f'{RAW}/naturalconv/dialog_release.json'))):
        if a.limit and i >= a.limit: break
        tu = [clean(t) for t in r.get('content') or []]
        if r.get('dialog_id') not in train or len(tu) < 6 or any(not t or len(t) > 400 for t in tu) or zh_bad('\n'.join(tu), talk=True): st['naturalconv_dropped'] += 1; continue
        lab = zh_speakers(rng); w.add('\n'.join(f'{lab[k % 2]}：{t}' for k, t in enumerate(tu))); st['naturalconv'] += 1
    with zipfile.ZipFile(f'{RAW}/kdconv/data.zip') as z:
        for dom in ('film', 'music', 'travel'):
            for i, r in enumerate(json.loads(z.read(f'data/{dom}/train.json'))):
                if a.limit and i >= a.limit: break
                tu = [clean(m.get('message')) for m in r.get('messages') or []]
                if len(tu) < 6 or any(not t for t in tu) or zh_bad('\n'.join(tu), talk=True): st['kdconv_dropped'] += 1; continue
                lab = zh_speakers(rng); w.add('\n'.join(f'{lab[k % 2]}：{t}' for k, t in enumerate(tu))); st['kdconv'] += 1
    # COIG-CQIA: answers written by people (no model-written answers; joke / moderation subsets left out)
    for f in sorted(glob.glob(f'{RAW}/coig_cqia/*/*.jsonl')):
        sub = f.split('/')[-2]
        if sub in ('ruozhiba', 'coig_pc', 'human_value', 'segmentfault', 'xhs', 'douban', 'exam'): continue      # jokes, moderation, code forum, ads, film synopses, unaudited exam keys
        for i, l in enumerate(open(f, encoding='utf-8')):
            if a.limit and i >= a.limit: break
            try: r = json.loads(l)
            except Exception: continue
            q = clean((r.get('instruction') or '') + ('\n' + r['input'] if r.get('input') else '')); ans = clean(re.sub(r'\s*#{2,6}\s*', '\n', r.get('output') or ''))
            if ZH_PROMPTY.search(q) or zh_bad(q + '\n' + ans) or 'medicine' in f or r.get('answer_from') == 'llm' or len(ans) < 40 or len(ans) > 4000 or len(q) < 4 or URL.search(ans) or PROMO.search(ans) or AI.search(ans) or len(ZH.findall(ans)) < 0.5 * len(ans): st[f'coig_{sub}_dropped'] += 1; continue
            w.add(f'问：{q}\n答：{ans}' if rng.random() < .5 else f'{q}\n\n{ans}'); st[f'coig_{sub}'] += 1
    w.close(dict(st))


BUILD = dict(dialog=b_dialog, chat=b_chat, logic=b_logic, zhwiki=b_zhwiki, zhqa=b_zhqa, talk=b_talk, zhtalk=b_zhtalk)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('names'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); decon = D.Decon()
    for n in a.names.split(','):
        print('BUILD20', n, flush=True); BUILD[n](a, decon)
    print('BUILD20_DONE', a.names, flush=True)
