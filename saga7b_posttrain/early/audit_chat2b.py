"""Read-only quality audit of /workspace/saga_chat_2b_20261125/clean/final_v1/selected.train.jsonl (2026-11-26.
The file is globally hash-shuffled by its selector, so the first N lines are a random sample. Per sample: structure, lengths,
repetition / loop risk, truncated or abrupt endings, refusals and assistant boilerplate, leaked <think> tags, language mismatch,
exact duplicates, and test-set contamination with the project's rule (decon_scan18: 13-token windows of the 59 test sets in
/opt/evals17/decon_all23, >= max(3, 20%) of an item's windows). Writes the numbers and flagged examples to OUT.
usage: audit_chat2b.py N OUT"""
import collections, hashlib, json, re, sys
import numpy as np
sys.path.insert(0, '/opt/keyframe-v12-20261106')
N, OUT = int(sys.argv[1]), sys.argv[2]
F = '/workspace/saga_chat_2b_20261125/clean/final_v1/selected.train.jsonl'
CJK = re.compile(r'[一-鿿]')
REFUSE = re.compile(r"\b(as an ai|as a language model|i('m| am) (just )?an ai|i cannot (help|assist|provide)|i can't (help|assist)|i'm sorry, but i can)|作为一个?(人工智能|AI|语言模型)|我无法(提供|协助|帮助)", re.I)
END_OK = re.compile(r'([.!?。！？…）)\]}"”’`*_~:;：；|]|```|\$\$|\\\]|</\w+>|\d)\s*$')


def rep_frac(t, n):
    w = list(t.replace(' ', '')) if len(CJK.findall(t[:2000])) > 0.3 * max(1, len(t[:2000])) else t.split()
    if len(w) < 2 * n: return 0.0
    g = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]; c = collections.Counter(g)
    return sum(v for v in c.values() if v > 1) / len(g)


rows = []
with open(F) as f:
    for i, l in enumerate(f):
        if i >= N: break
        rows.append(json.loads(l))
st = collections.Counter(); ex = collections.defaultdict(list); by_cat = collections.defaultdict(collections.Counter)
hp, ha = collections.Counter(), collections.Counter(); alen = []
for r in rows:
    m = r.get('messages') or []; cat = r.get('category', '?'); by_cat[cat]['n'] += 1
    asst = [x['content'] for x in m if x.get('role') == 'assistant']; user = [x['content'] for x in m if x.get('role') == 'user']
    if not asst or not user: st['no_assistant_or_user'] += 1; continue
    a = asst[-1]; u = user[0]; alen.append(len(a)); st['turns_multi'] += len(asst) > 1
    hp[hashlib.md5(u.encode()).hexdigest()] += 1; ha[hashlib.md5(a.encode()).hexdigest()] += 1
    flags = []
    if len(a.strip()) < 20: flags.append('very_short')
    if rep_frac(a, 10) > 0.25: flags.append('repetitive')
    if len(a) > 400 and not END_OK.search(a[-40:]): flags.append('abrupt_end')
    if REFUSE.search(a[:400]): flags.append('refusal_or_ai_boilerplate')
    if '<think>' in a or '</think>' in a: flags.append('think_tag')
    zu, za = len(CJK.findall(u)) > 0.2 * max(1, len(u)), len(CJK.findall(a)) > 0.2 * max(1, len(a))
    if zu and not za and cat != 'multilingual' and len(a) > 200: flags.append('zh_prompt_non_zh_answer')
    for fl in flags:
        st[fl] += 1; by_cat[cat][fl] += 1
        if len(ex[fl]) < 6: ex[fl].append(dict(id=r.get('id'), source=r.get('source'), user=u[:300], assistant_tail=a[-300:] if fl == 'abrupt_end' else a[:400]))
st['dup_prompt_rows'] = sum(v - 1 for v in hp.values() if v > 1); st['dup_answer_rows'] = sum(v - 1 for v in ha.values() if v > 1)
# contamination (project rule)
import decon_scan18 as S
from tokenizers import Tokenizer
H, ITEM, NWIN, BM, BENCH, NAMES = S.build_index('/opt/evals17/decon_all23'); tok = Tokenizer.from_file(S.R.T65)
cont = collections.Counter(); cex = []
texts = ['\n'.join(x['content'] for x in (r.get('messages') or [])) for r in rows]
for k in range(0, len(texts), 2000):
    for r, enc in zip(rows[k:k + 2000], tok.encode_batch(texts[k:k + 2000])):
        ids = np.array(enc.ids, dtype=np.uint16)
        if len(ids) < S.N + 1: continue
        h = S.R.ngram_hashes(ids); c = np.flatnonzero(BM[(h & np.uint64((1 << S.BITS) - 1)).astype(np.int64)])
        if not len(c): continue
        hc = np.unique(h[c]); p = np.minimum(np.searchsorted(H, hc), len(H) - 1); ok = H[p] == hc
        if not ok.any(): continue
        items, cnt = np.unique(ITEM[p[ok]], return_counts=True)
        hit = [(int(it), int(n)) for it, n in zip(items, cnt) if n >= max(S.MIN_WIN, S.FRAC * NWIN[it])]
        if hit:
            b = NAMES[BENCH[hit[0][0]]]; cont[b] += 1
            if len(cex) < 12: cex.append(dict(id=r.get('id'), source=r.get('source'), bench=b, user=(r['messages'][0]['content'])[:300]))
res = dict(sample=len(rows), stats={k: v for k, v in st.items()}, rates_pct={k: round(100 * v / len(rows), 3) for k, v in st.items()},
           answer_chars_median=int(np.median(alen)), answer_chars_p90=int(np.percentile(alen, 90)),
           by_category={c: dict(v) for c, v in by_cat.items()}, contaminated=dict(cont), contaminated_pct=round(100 * sum(cont.values()) / len(rows), 3),
           examples=ex, contamination_examples=cex)
json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False)
print('AUDIT', json.dumps({k: res[k] for k in ('sample', 'rates_pct', 'answer_chars_median', 'contaminated_pct', 'contaminated')}, ensure_ascii=False))
