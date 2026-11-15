"""nvagr39: the two NVIDIA-Data-Agreement sets (18:2x UTC), slices of the top tiers.
Access: HF token read from /opt/t18/secrets/hf.token into the token argument only (never printed / exported / copied);
files were downloaded by nvpeek2.py into /opt/t18/weak/m39/nv (local disk).
  dqa_nvagr_m39    Nemotron-CC-v2.1 High-Quality-DQA part 0: web document + generated "Question: ... Answer: ..." pairs;
                   kept only with >= 2 such pairs; the questions go to decon39's question level
  hqsyn_nvagr_m39  Nemotron-CC-v2.1 High-Quality-Synthetic part 0 (rephrase styles counted and reported)
  ccmath_nvagr_m39 Nemotron-CC-Math-v1 4plus part 0, NVIDIA quality score nemocurator_int_scores >= 3
Every set: chat / think markup dropped, decon39, and a 150-document DeepSeek judge sample ("none / minor / major" factual
or mathematical errors); a set is rejected if more than 10% of the sample has major errors (FinePhrase failed this kind of
check at 54-70%).
usage: nvagr39.py <rows per set>"""
import os, sys, re, glob, json, random, collections, ast
sys.path.insert(0, '/opt/t18/weak')
from m39lib import finalize
D = '/opt/t18/weak/m39/nv'
BAD = re.compile(r'<think>|</think>|^\s*(User|Assistant|System)\s*:|<\|', re.M)
QL = re.compile(r'(?m)^Question:\s*(.+)$')
def meta(m):
    if isinstance(m, dict): return m
    try: return ast.literal_eval(m)
    except Exception: return {}
JUDGE = """Below is a document from a web-derived training corpus. Judge only its factual and mathematical correctness (not style).
Reply with exactly one word: none (no errors), minor (small slips), or major (wrong facts, wrong math, or misleading claims).

DOCUMENT:
{t}"""
def judge(texts, tag):
    from ds39 import chat, spent
    from concurrent.futures import ThreadPoolExecutor
    smp = random.Random(tag).sample(texts, min(150, len(texts)))
    def one(t):
        out = (chat([{'role': 'user', 'content': JUDGE.format(t=t[:5000])}], f'nvagr_judge_{tag}', max_tokens=3) or '').strip().lower()
        return 'major' if out.startswith('major') else 'minor' if out.startswith('minor') else 'none' if out.startswith('none') else 'unparsed'
    with ThreadPoolExecutor(12) as ex: R = collections.Counter(ex.map(one, smp))
    n = sum(v for k, v in R.items() if k != 'unparsed'); major = 100 * R['major'] / max(1, n)
    print('NVAGR judge', tag, dict(R), 'major %.1f%%' % major, 'spent $%.3f' % spent(), flush=True)
    return major, dict(R)
def load(sub, N, cols):
    import pyarrow.parquet as pq
    p = glob.glob(f'{D}/{sub}/*.parquet')[0]; out = []
    for b in pq.ParquetFile(p).iter_batches(batch_size=20000, columns=cols):
        out += b.to_pylist()
        if len(out) >= N: break
    return out[:N]
def main(N):
    # DQA
    C = collections.Counter(); docs = []
    for r in load('Nemotron-CC-v2.1/High-Quality-DQA', N, ['text']):
        t = (r['text'] or '').strip(); qs = QL.findall(t)
        if BAD.search(t): C['markup'] += 1; continue
        if len(qs) < 2: C['lt2_qa_pairs'] += 1; continue
        docs.append({'text': t, 'qs': qs[:8]})
    major, R = judge([d['text'] for d in docs], 'dqa'); print('NVAGR dqa', dict(C), flush=True)
    if major <= 10: finalize('dqa_nvagr_m39', docs)
    else: print('NVAGR REJECT dqa major errors above 10%', flush=True)
    # HQ-Synthetic
    C = collections.Counter(); docs = []
    for r in load('Nemotron-CC-v2.1/High-Quality-Synthetic', N, ['text', 'metadata']):
        t = (r['text'] or '').strip(); C['style_' + str(meta(r['metadata']).get('rephrase_prompt'))] += 1
        if BAD.search(t): C['markup'] += 1; continue
        docs.append({'text': t, 'qs': QL.findall(t)[:8]})
    major, R = judge([d['text'] for d in docs], 'hqsyn'); print('NVAGR hqsyn', dict(C), flush=True)
    if major <= 10: finalize('hqsyn_nvagr_m39', docs, prose=True)
    else: print('NVAGR REJECT hqsyn major errors above 10%', flush=True)
    # CC-Math 4plus
    C = collections.Counter(); docs = []
    for r in load('Nemotron-CC-Math-v1/4plus', N * 2, ['text', 'metadata']):
        t = (r['text'] or '').strip(); m = meta(r['metadata'])
        if (m.get('nemocurator_int_scores') or 0) < 3: C['nemocurator_lt3'] += 1; continue
        if BAD.search(t): C['markup'] += 1; continue
        docs.append({'text': t, 'qs': []})
        if len(docs) >= N: break
    major, R = judge([d['text'] for d in docs], 'ccmath'); print('NVAGR ccmath', dict(C), flush=True)
    if major <= 10: finalize('ccmath_nvagr_m39', docs, ng_need=10**9)
    else: print('NVAGR REJECT ccmath major errors above 10%', flush=True)
if __name__ == '__main__':
    main(int(sys.argv[1]))
    print('NVAGR_DONE', flush=True)
