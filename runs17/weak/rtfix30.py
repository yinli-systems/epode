"""MedMCQA lost every 'rt' in most texts ('impoant', 'aery', 'moality', 'sho distance'); repair: a word that is not a
known word gets 'rt' re-inserted at the position that makes the most frequent known word.  Vocabulary: MedMCQA texts that
still contain 'rt' (clean), AQuA questions + rationales, HellaSwag contexts.  Positive control on held-out clean texts."""
import re, collections, random, json
import pandas as pd
WORD = re.compile(r"[A-Za-z]+")
def build_vocab(texts):
    V = collections.Counter()
    for t in texts: V.update(w.lower() for w in WORD.findall(t))
    return V
def fix_word(w, V):
    lw = w.lower()
    if w.isupper() and len(w) > 1: return w                  # abbreviations (PA, ECG)
    if len(lw) < 2: return w
    best, bc = None, 0
    for i in range(1, len(lw) + 1):
        c = lw[:i] + 'rt' + lw[i:]
        if V[c] > bc: best, bc = c, V[c]
    if best is None or bc < max(5, 20 * V[lw]): return w     # the repaired word must be far more common than the form
    return best[0].upper() + best[1:] if w[0].isupper() else best
JOIN = re.compile(r'([a-z]{2,})([A-Z][a-z]{2,})')            # 'arteryThe', 'relationshipRapport' (lost spaces)
DOT = re.compile(r'([a-z]{2,})\.([A-Z][a-z])')                # 'moality.Oral'
def spaces(t):
    return DOT.sub(r'\1. \2', JOIN.sub(r'\1 \2', t))
def repair(t, V):
    return WORD.sub(lambda m: fix_word(m.group(0), V), spaces(t))
def vocab_and_control():
    d = pd.read_parquet('/opt/t18/weak/hf/openlifescienceai__medmcqa/data/train-00000-of-00001.parquet')
    clean = d[d.exp.fillna('').str.contains('rt')]
    rng = random.Random(7); idx = list(clean.index); rng.shuffle(idx); ctl = idx[:2000]; ctl_set = set(ctl)
    texts = []                                                # only FIELDS that still contain 'rt' (others may be damaged)
    for i, r in d.iterrows():
        if i in ctl_set: continue
        for f in ('exp', 'question', 'opa', 'opb', 'opc', 'opd'):
            v = r[f]
            if isinstance(v, str) and 'rt' in v: texts.append(v)
    a = pd.read_parquet('/opt/t18/weak/hf/deepmind__aqua_rat/raw/train-00000-of-00001.parquet')
    texts += a.question.tolist() + a.rationale.tolist()
    for l in open('/opt/t18/avg8q/res_avg_27000/avg8/hellaswag.samples.jsonl'):
        x = json.loads(l)
        if x['task'] == 'hellaswag':
            doc = x['doc'] if isinstance(x['doc'], dict) else json.loads(x['doc']); texts.append(doc['ctx'])
    V = build_vocab(texts)
    # positive control: delete 'rt' from held-out clean explanations, repair, compare word by word
    n_aff = n_ok = n_false = n_words = 0; unchanged_clean = 0; ex = []
    for i in ctl:
        orig = spaces(clean.loc[i, 'exp']); broken = orig.replace('rt', ''); fixed = repair(broken, V)
        ow, bw, fw = WORD.findall(orig), WORD.findall(broken), WORD.findall(fixed)
        if len(ow) != len(fw): continue
        for o, b, f in zip(ow, bw, fw):
            n_words += 1
            if o != b:
                n_aff += 1; n_ok += (f == o)
                if f != o and len(ex) < 12: ex.append((o, b, f))
            elif f != o: n_false += 1
        unchanged_clean += repair(orig, V) == orig
    print(f'CONTROL held-out clean exps: words {n_words}, words that lost rt {n_aff}, restored exactly {100*n_ok/max(1,n_aff):.2f}%, '
          f'false changes on intact words {n_false} ({100*n_false/max(1,n_words-n_aff):.3f}%); clean texts left untouched by repair '
          f'{100*unchanged_clean/len(ctl):.1f}%', flush=True)
    print('  misses (orig, broken, repaired):', ex, flush=True)
    return V
def vocab_full():
    d = pd.read_parquet('/opt/t18/weak/hf/openlifescienceai__medmcqa/data/train-00000-of-00001.parquet')
    texts = [v for f in ('exp', 'question', 'opa', 'opb', 'opc', 'opd') for v in d[f].tolist() if isinstance(v, str) and 'rt' in v]
    a = pd.read_parquet('/opt/t18/weak/hf/deepmind__aqua_rat/raw/train-00000-of-00001.parquet')
    texts += a.question.tolist() + a.rationale.tolist()
    for l in open('/opt/t18/avg8q/res_avg_27000/avg8/hellaswag.samples.jsonl'):
        x = json.loads(l)
        if x['task'] == 'hellaswag':
            doc = x['doc'] if isinstance(x['doc'], dict) else json.loads(x['doc']); texts.append(doc['ctx'])
    return build_vocab(texts)
def clean_field(t, V, c=None):
    t = spaces(t)
    if 'rt' in t: return t                                    # field kept its 'rt's: not damaged, leave words alone
    f = repair(t, V)
    if c is not None and f != t: c['rt_repaired_fields'] += 1
    return f
if __name__ == '__main__':
    vocab_and_control()
