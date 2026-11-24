"""RAG SFT data: retrieve top-5 for NQ-open / SQuAD train questions; positives (gold in passages): teacher answers from the
passages with [n] citations, kept only if the answer contains gold; negatives (passages filtered to exclude gold): teacher
says plainly the passages don't contain it (optionally a clearly-marked guess). 30% answered in Chinese.
usage: r12_rag.py OUT.jsonl"""
import json, os, random, re, sys
sys.path.insert(0, '/opt/saga_loop/code')
from rag_lib import Retriever, rag_prompt
from datasets import load_dataset
OUT = sys.argv[1]; R = random.Random(5)
qs = []
for r in load_dataset('google-research-datasets/nq_open', split='train').shuffle(seed=2).select(range(3500)): qs.append((r['question'], r['answer']))
for r in load_dataset('rajpurkar/squad', split='train').shuffle(seed=2).select(range(2500)): qs.append((r['question'], r['answers']['text']))
# start vLLM first (its engine process must be created before this process initialises CUDA), then the retriever
from vllm import LLM, SamplingParams
llm = LLM(os.environ['TEACHER'], max_model_len=16384, gpu_memory_utilization=float(os.environ.get('UTIL', '0.40')), seed=5, attention_backend='TRITON_ATTN')
ret = Retriever(); hits = ret.search([q for q, _ in qs], k=12); del ret
norm = lambda s: re.sub(r'\W+', ' ', s.lower()).strip()
jobs = []
for (q, gold), h in zip(qs, hits):
    has = [p for p, _, _ in h if any(norm(g) in norm(p) for g in gold)]
    no = [p for p, _, _ in h if not any(norm(g) in norm(p) for g in gold)]
    zh = R.random() < 0.3
    if has and R.random() < 0.78:
        ps = has[:1] + no[:4]; R.shuffle(ps); jobs.append(dict(q=q, gold=gold, ps=ps, zh=zh, pos=True))
    elif len(no) >= 5:
        jobs.append(dict(q=q, gold=gold, ps=no[:5], zh=zh, pos=False))
SYS = """Answer the user's question using ONLY the reference passages. Cite the passage numbers you used like [2]. Be concise and direct
(1-3 sentences). If the passages do not contain the answer, say so plainly first (e.g. "The passages don't say." / "资料里没有提到这一点。"),
then you may add your best guess clearly marked as uncertain. Never present a guess as fact. {lang}"""
o = llm.chat([[{'role': 'system', 'content': SYS.format(lang='Reply in Chinese.' if j['zh'] else 'Reply in English.')}, {'role': 'user', 'content': rag_prompt(j['q'], j['ps'], j['zh'])}] for j in jobs],
             SamplingParams(temperature=0.3, max_tokens=300, seed=5), use_tqdm=False)
out, st = [], dict(pos=0, neg=0, drop=0)
ABST = re.compile(r"don't say|do not (say|contain|mention)|not (mentioned|stated|in the passages)|没有提到|没有提及|未提及|资料里没有|资料中没有|没有相关")
for j, r in zip(jobs, o):
    a = r.outputs[0].text.strip()
    ok = (any(norm(g) in norm(a) for g in j['gold']) and '[' in a) if j['pos'] else bool(ABST.search(a))
    if not ok or r.outputs[0].finish_reason != 'stop': st['drop'] += 1; continue
    st['pos' if j['pos'] else 'neg'] += 1
    out.append(dict(id=f"rag-{len(out)}", src='r12_rag_' + ('pos' if j['pos'] else 'neg'), messages=[{'role': 'user', 'content': rag_prompt(j['q'], j['ps'], j['zh'])}, {'role': 'assistant', 'content': a}]))
with open(OUT, 'w') as f:
    for x in out: f.write(json.dumps(x, ensure_ascii=False) + '\n')
print('R12_RAG', json.dumps(st), len(out))
