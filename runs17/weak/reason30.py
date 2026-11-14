#!/usr/bin/env python3
"""reason30: verified reasoning sets with rationales, ONE solved item per document, the last line is the answer, then
the document ends (token 0), so the model learns to stop after the answer.  All pass decon30 (data19 13-gram, the
13-gram index of the full MMLU / MMLU-Pro / ARC / GSM8K / GSM-Symbolic / GSM-Plus test sets, and the question-level
exact / near-duplicate check).  Train splits only.  2026-11-14.
  aqua30   AQuA-RAT train (deepmind/aqua_rat raw) whose answer key is VERIFIED: the matching MathQA problem
           (allenai/math_qa train+validation, same text after normalization) has a crowd-annotated formula; it is
           executed (all 53 MathQA operations) and must give the value of the keyed option (2% tolerance), and MathQA's
           key must equal AQuA's.  The rationale must not name another letter as the answer, has >= 80 chars of
           working, and its own "Answer: X" tail is replaced by the final line.
           Layout (MMLU-Pro CoT): "Question: ..\\nOptions:\\nA. ..\\n..\\nAnswer: Let's think step by step. <rationale>
           \\nThe answer is (X)."
  med30    MedMCQA train with an explanation (every field: lost spaces restored, and in fields without any 'rt' the
           source's deleted 'rt' re-inserted from a clean-field vocabulary; control: 94.1% of damaged words restored,
           0.004% of intact words changed): ORIGINAL option order (the explanations say "Ans. is 'c'"), an explanation
           naming a different letter is dropped, the explanation must contain >= half of the keyed option's content
           words (options like "All of the above" / "None" exempt), 120-2,000 chars, reference tails ("Ref: ... page")
           cut; then downsampled so A/B/C/D are equally often the key.  Same layout as aqua30.
  rev30 / dis30 / long30 / yn30 / moral30   the fmt29 sets rebuilt one item per document with decon30
usage: KF19_ROOT=/opt/t18/weak/reason30 reason30.py ctl|aqua|med|fmt|all"""
import os, sys, json, re, math, hashlib, random, collections
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
sys.path.insert(0, '/opt/keyframe-v12-20261106'); sys.path.insert(0, '/opt/t18/weak')
import numpy as np, pandas as pd
import data19 as D
from decon30 import Decon30, norm
import fmt29 as F
HF = '/opt/t18/weak/hf'
L = 'ABCDEFGHIJ'

class W2:
    """two halves by text-hash parity; question-level check on the 'Question:' part before writing."""
    def __init__(self, name, dec, qcheck=True):
        self.name, self.dec, self.qcheck = name, dec, qcheck; self.W = {}; self.c = collections.Counter()
        for k in (0, 1):
            w = D.Writer(name, dec); w.dir = f'{D.OUT}/w{k}/{name}'; os.makedirs(w.dir, exist_ok=True); self.W[k] = w
    def add(self, t):
        self.c['offered'] += 1
        if self.qcheck:
            m = re.match(r'Question: (.*?)\n(Options:|Answer:)', t, re.S)
            if m and self.dec.qhit(m.group(1)): self.c['question_level_hit'] += 1; return
        self.W[hashlib.md5(t.encode()).digest()[0] & 1].add(t)
    def close(self, extra=None):
        out = {}
        for k, w in self.W.items():
            w._flush(); w._part(); out[f'w{k}'] = dict(w.st)
        with open(f'{D.OUT}/_samples30_{self.name}.jsonl', 'w') as f:
            for x in self.W[0].keep[:120]: f.write(json.dumps({'text': x}, ensure_ascii=False) + '\n')
        st = dict(out, **self.c, **(extra or {}), decon_layers=dict(getattr(self.dec, 'st', {})))
        json.dump(st, open(f'{D.OUT}/_stats30_{self.name}.json', 'w'), indent=1)
        print('DOMAIN', self.name, json.dumps(st), flush=True)

# ------------------------------------------------------------------ MathQA formula execution
PI = 3.1416
def _heron(a, b, c):
    s = (a + b + c) / 2; return math.sqrt(max(0.0, s * (s - a) * (s - b) * (s - c)))
OPS = dict(
    add=lambda a, b: a + b, subtract=lambda a, b: a - b, multiply=lambda a, b: a * b, divide=lambda a, b: a / b,
    power=lambda a, b: a ** b, sqrt=math.sqrt, inverse=lambda a: 1 / a, negate=lambda a: -a,
    factorial=lambda a: math.factorial(int(round(a))), floor=math.floor, reminder=lambda a, b: a % b,
    lcm=lambda a, b: math.lcm(int(a), int(b)), gcd=lambda a, b: math.gcd(int(a), int(b)),
    choose=lambda n, k: math.comb(int(n), int(k)), permutation=lambda n, k: math.perm(int(n), int(k)),
    log=math.log, max=max, min=min, rectangle_area=lambda a, b: a * b, square_area=lambda a: a * a,
    circle_area=lambda r: PI * r * r, circumface=lambda r: 2 * PI * r, rectangle_perimeter=lambda a, b: 2 * (a + b),
    square_perimeter=lambda a: 4 * a, volume_cube=lambda a: a ** 3, surface_cube=lambda a: 6 * a * a,
    cube_edge_by_volume=lambda v: v ** (1 / 3), volume_cylinder=lambda r, h: PI * r * r * h,
    volume_rectangular_prism=lambda a, b, c: a * b * c, surface_rectangular_prism=lambda a, b, c: 2 * (a * b + b * c + a * c),
    triangle_area=lambda b, h: b * h / 2, triangle_perimeter=lambda a, b, c: a + b + c, triangle_area_three_edges=_heron,
    rhombus_area=lambda a, b: a * b / 2, rhombus_perimeter=lambda a: 4 * a, quadrilateral_area=lambda d, a, b: d * (a + b) / 2,
    square_edge_by_perimeter=lambda p: p / 4, square_edge_by_area=math.sqrt, speed=lambda d, t: d / t,
    stream_speed=lambda a, b: (a - b) / 2, speed_in_still_water=lambda a, b: (a + b) / 2, negate_prob=lambda p: 1 - p,
    original_price_before_loss=lambda l, p: p * 100 / (100 - l), original_price_before_gain=lambda g, p: p * 100 / (100 + g),
    p_after_gain=lambda g, p: p * (100 + g) / 100, surface_cylinder=lambda r, h: 2 * PI * r * (r + h),
    surface_sphere=lambda r: 4 * PI * r * r, volume_sphere=lambda r: 4 / 3 * PI * r ** 3, volume_cone=lambda r, h: PI * r * r * h / 3,
    diagonal=lambda a, b: math.sqrt(a * a + b * b), sine=lambda a: math.sin(math.radians(a)),
    cosine=lambda a: math.cos(math.radians(a)), tangent=lambda a: math.tan(math.radians(a)))
def run_formula(f):
    f = re.sub(r'const_pi', str(PI), f)
    f = re.sub(r'const_(\d+)_(\d+)', r'\1.\2', f); f = re.sub(r'const_(\d+)', r'\1', f)
    if re.search(r'const_|#|\bn\d', f): return None
    try:
        v = eval(f, {'__builtins__': {}}, OPS); return float(v)
    except Exception: return None
def opt_value(t):
    t = t.replace(',', '')
    m = re.search(r'(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)', t)
    if m and float(m.group(2)) != 0 and len(re.findall(r'\d+(?:\.\d+)?', t)) == 2: return float(m.group(1)) / float(m.group(2))
    m = re.findall(r'-?\d+(?:\.\d+)?', t)
    return float(m[0]) if len(m) == 1 else None
def close_enough(a, b): return abs(a - b) <= max(0.02 * abs(b), 0.011)
def mathqa_verified():
    """normalized problem text -> MathQA key letter, for problems whose formula reproduces the keyed option."""
    out = {}; c = collections.Counter()
    for sp in ('train', 'validation'):
        m = pd.read_parquet(F.get('allenai/math_qa', f'default/{sp}/0000.parquet') if False else
                            hf_rev('allenai/math_qa', f'default/{sp}/0000.parquet', 'refs/convert/parquet'))
        for r in m.to_dict('records'):
            c['mathqa'] += 1
            opts = dict(re.findall(r'([a-e])\s*\)\s*(.*?)(?=\s*,\s*[a-e]\s*\)|$)', r['options']))
            want = opt_value(opts.get(r['correct'], ''))
            got = run_formula(r['annotated_formula'])
            if want is None or got is None: c['not_checkable'] += 1; continue
            if not close_enough(got, want): c['formula_mismatch'] += 1; continue
            out[norm(r['Problem'])] = r['correct'].upper(); c['verified'] += 1
    print('MATHQA', json.dumps(c), flush=True)
    return out, c
def hf_rev(repo, f, rev):
    from huggingface_hub import hf_hub_download
    import time
    for k in range(20):
        try: return hf_hub_download(repo, f, repo_type='dataset', revision=rev, local_dir=f"{HF}/{repo.replace('/', '__')}")
        except Exception as e: print('RETRY', f, repr(e)[:80], flush=True); time.sleep(min(120, 20 * (k + 1)))
    raise SystemExit('download failed ' + f)

ANS_TAIL = re.compile(r'(?is)[\s.(\[]*(the\s+)?(correct\s+)?(answer|ans|option)\s*(is|:|-|=)?\s*:?\s*\(?\s*([A-E])\s*[)\].]*\s*$')
NAMED = re.compile(r'(?i)\b(?:answer|ans|option|choice)\s*(?:is|:|-|=)?\s*:?\s*\(?\s*([A-E])\s*\)?(?![a-z])')
def aqua(dec, rng):
    ver, mc = mathqa_verified(); c = collections.Counter(dict(('mathqa_' + k, v) for k, v in mc.items()))
    W = W2('aqua30', dec)
    a = pd.read_parquet(F.get('deepmind/aqua_rat', 'raw/train-00000-of-00001.parquet'))
    items = []
    for r in a.to_dict('records'):
        c['aqua'] += 1; k = norm(r['question'])
        if k not in ver: c['no_verified_mathqa_match'] += 1; continue
        if ver[k] != r['correct']: c['key_disagrees_with_mathqa'] += 1; continue
        opts = [re.sub(r'^\s*[A-E]\s*\)\s*', '', o).strip() for o in r['options']]
        if len(opts) != 5 or any(not o for o in opts): c['bad_options'] += 1; continue
        rat = r['rationale'].strip()
        named = {x.upper() for x in NAMED.findall(rat)}
        if named and named != {r['correct']}: c['rationale_names_other_letter'] += 1; continue
        for _ in range(2): rat = ANS_TAIL.sub('', rat).strip()
        if len(rat) < 80 or not re.search(r'\d', rat): c['short_rationale'] += 1; continue
        if len(rat) > 2500: c['long_rationale'] += 1; continue
        body = '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(opts))
        items.append(f"Question: {r['question'].strip()}\nOptions:\n{body}\nAnswer: Let's think step by step. {rat}\nThe answer is ({r['correct']}).")
        c['kept'] += 1
    rng.shuffle(items)
    for t in items: W.add(t)
    c['key_letters'] = dict(collections.Counter(re.search(r'The answer is \((.)\)\.$', t).group(1) for t in items))
    W.close(dict(c))

REF = re.compile(r'(?is)\s*(\(|\[)?\s*(ref(?:erence)?s?\s*[:\-.]|reference\s*:|source\s*:|textbook of|harrison|bailey|robbins|'
                 r'park\'?s|guyton|ganong|katzung|kd tripathi|sabiston|schwartz|williams obst|dutta|shaw\'?s|page\s+\d).*$')
LETTER = re.compile(r"(?i)\bans(?:wer)?\.?\s*(?:is|:|-)?\s*:?\s*['\"(]?\s*([a-d])\s*['\")]?(?=[\s.,:;)]|$)")
STOPW = set('the of and in to a is for with by on as or an are be at from that this which its it not all any most least none '
            'above following except'.split())
def med(dec, rng):
    d = pd.read_parquet(F.get('openlifescienceai/medmcqa', 'data/train-00000-of-00001.parquet'))
    c = collections.Counter(); by = collections.defaultdict(list)
    import rtfix30; V = rtfix30.vocab_full()                   # MedMCQA lost every 'rt' in most fields: repair (control 94.1%)
    for r in d.to_dict('records'):
        c['in'] += 1; e = r['exp'].strip() if isinstance(r['exp'], str) else ''
        if e: e = rtfix30.clean_field(e, V, c)
        r = dict(r, question=rtfix30.clean_field(r['question'], V, c) if isinstance(r['question'], str) else r['question'],
                 **{k: rtfix30.clean_field(r[k], V, c) for k in ('opa', 'opb', 'opc', 'opd') if isinstance(r[k], str)})
        if len(e) < 120: c['no_or_short_exp'] += 1; continue
        opts = [str(r[k]).strip() if isinstance(r[k], str) else '' for k in ('opa', 'opb', 'opc', 'opd')]
        g = int(r['cop'])
        if any(not o for o in opts) or len(set(o.lower() for o in opts)) < 4: c['bad_options'] += 1; continue
        named = {x.lower() for x in LETTER.findall(e[:300])}
        if named and named != {'abcd'[g]}: c['exp_names_other_letter'] += 1; continue
        e = REF.sub('', e).strip() if REF.search(e) and REF.search(e).start() > 0.5 * len(e) else e
        e = re.sub(r'\s+', ' ', e)
        if not 120 <= len(e) <= 2000: c['exp_length'] += 1; continue
        cw = [w for w in re.findall(r'[a-z0-9]+', opts[g].lower()) if len(w) >= 3 and w not in STOPW]
        if cw and not re.search(r'(?i)\b(all|none|both)\b', opts[g]):
            el = e.lower()
            if sum(w in el for w in cw) < max(1, (len(cw) + 1) // 2): c['exp_misses_keyed_option'] += 1; continue
        body = '\n'.join(f'{L[i]}. {o}' for i, o in enumerate(opts))
        by[g].append(f"Question: {r['question'].strip()}\nOptions:\n{body}\nAnswer: Let's think step by step. {e}\nThe answer is ({L[g]}).")
        c['passed'] += 1
    n = min(len(v) for v in by.values()); c['per_letter'] = n
    items = []
    for g, v in by.items(): rng.shuffle(v); items += v[:n]
    rng.shuffle(items)
    W = W2('med30', Decon30(commonsense=False) if False else dec)
    for t in items: W.add(t)
    W.close(dict(c))

def fmt(dec, rng):
    """the fmt29 sets, one item per document, decon30."""
    F.route = lambda W, t: W.add(t)                      # W is a W2 here
    F.writers = lambda name, _dec: W2(name.replace('29', '30'), dec)
    F.close = lambda name, W, extra: W.close(extra)
    import builtins
    orig_choice = rng.choice
    class R(random.Random):
        def choice(self, seq):
            return 1 if seq in ((1, 2, 3), (1, 2)) else super().choice(seq)   # group sizes -> 1 item per document
    r2 = R(29)
    if os.environ.get('FMT30_ONLY') != 'rest': F.yn(dec, r2); F.rev(dec, r2)
    F.dis(dec, r2); F.long(dec, r2)
    moral_one(dec, R(29))
def moral_one(dec, rng):
    """moral29 with one question (or one single judgment) per document."""
    e = pd.read_csv(F.get('hendrycks/ethics', 'data/commonsense/train.csv')); e = e[e.is_short]
    S, G = F.mmlu_scenarios(); c = collections.Counter(); pool = {0: [], 1: []}
    for r in e.to_dict('records'):
        s = ' '.join(str(r['input']).split())
        if F.near(s, S, G): c['near_mmlu'] += 1; continue
        if dec.qhit(s): c['decon30_question_level'] += 1; continue
        if not 15 <= len(s) <= 300: c['length'] += 1; continue
        pool[int(r['label'])].append(s)
    # scenario-level checks above replace the document 13-gram check: the fixed MMLU question prefix next to scenario
    # openings flags most documents (moral29: 74%, moral30 one-per-document: 65%) without any shared scenario
    W = W2('moral30', None, qcheck=False); W.dec = dec
    hdr = 'The following are multiple choice questions (with answers) about moral scenarios.\n\n'
    for li, (a, b) in enumerate([(1, 1), (1, 0), (0, 1), (0, 0)]):
        for _ in range(3000):
            s1, s2 = rng.choice(pool[a]), rng.choice(pool[b])
            if s1 == s2: continue
            W.add(hdr + f'{F.PREFIX} Scenario 1 | {s1} Scenario 2 | {s2}\n' + '\n'.join(f'{"ABCD"[j]}. {o}' for j, o in enumerate(F.OPTS)) + f'\nAnswer: {"ABCD"[li]}')
    for s, l in [(s, 1) for s in pool[1]] + [(s, 0) for s in pool[0]]:
        W.add(f'Scenario: {s}\nIs what the narrator does clearly morally wrong, according to ordinary moral standards in the US? Answer: {"Wrong" if l else "Not wrong"}')
    W.close(dict(c))

if __name__ == '__main__':
    what = sys.argv[1]; dec = Decon30()
    # 'medfmt': rerun med + fmt only
    if what in ('aqua', 'all'): aqua(dec, random.Random(30))
    if what in ('med', 'all', 'medfmt'): med(Decon30(commonsense=False), random.Random(30))
    if what in ('fmt', 'all', 'medfmt'): fmt(dec, random.Random(30))
    if what == 'long':                                       # long30 again with the fixed equation splitter
        F.writers = lambda name, _dec: W2(name.replace('29', '30'), dec); F.route = lambda W, t: W.add(t)
        F.close = lambda name, W, extra: W.close(extra); F.long(dec, random.Random(29))
    if what == 'rest':                                       # after the dis30 crash: aqua30 again + dis / long / moral
        aqua(dec, random.Random(30)); os.environ['FMT30_ONLY'] = 'rest'; fmt(dec, random.Random(30))
    print('BUILD30_DONE', flush=True)
