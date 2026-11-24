"""Closed-book vs RAG factual QA for an exported Saga model: NQ-open dev (400), SQuAD dev questions (300, answer in KB),
SimpleQA-verified (300, hard). Metric: normalized gold-answer inclusion; also abstention rate. usage: rag_eval.py HFX OUT.json"""
import json, sys, re, random
sys.path.insert(0, '/opt/saga_loop/code')
from rag_lib import Retriever, rag_prompt
from datasets import load_dataset
H, OUT = sys.argv[1], sys.argv[2]
sets = {}
sets['nq'] = [(r['question'], r['answer']) for r in load_dataset('google-research-datasets/nq_open', split='validation').select(range(400))]
sq = load_dataset('rajpurkar/squad', split='validation').shuffle(seed=3).select(range(300)); sets['squad'] = [(r['question'], r['answers']['text']) for r in sq]
try:
    sv = load_dataset('google/simpleqa-verified', split='eval' if False else None)
    sv = sv[list(sv.keys())[0]]; qk = [k for k in sv.features if 'problem' in k or 'question' in k][0]; ak = [k for k in sv.features if 'answer' in k][0]
    sets['simpleqa'] = [(r[qk], [r[ak]]) for r in sv.select(range(min(300, len(sv))))]
except Exception as e: print('no simpleqa', e)
from vllm import LLM, SamplingParams
import chat_format as CF
enc = CF.encoder('saga7b'); stop = [CF.END_ID['saga7b'], CF.EOT_ID['saga7b']]
llm = LLM(H, dtype='bfloat16', max_model_len=8192, gpu_memory_utilization=0.12, attention_backend='TRITON_ATTN', seed=1)   # before CUDA init here
ret = Retriever(); allq = [q for v in sets.values() for q, _ in v]; hits = ret.search(allq, k=5); del ret
tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0.0, max_tokens=120, stop_token_ids=stop)
cb = [CF.prompt_ids('saga7b', [{'role': 'user', 'content': q + '\nAnswer briefly.'}], enc) for q in allq]
rg = [CF.prompt_ids('saga7b', [{'role': 'user', 'content': rag_prompt(q, [p for p, _, _ in h])}], enc) for q, h in zip(allq, hits)]
o1 = llm.generate([{'prompt_token_ids': x} for x in cb], sp, use_tqdm=False); o2 = llm.generate([{'prompt_token_ids': x} for x in rg], sp, use_tqdm=False)
norm = lambda s: re.sub(r'\W+', ' ', str(s).lower()).strip()
ABST = re.compile(r"don't say|do not|not mentioned|没有提到|资料里没有|资料中没有|i don't know|not sure", re.I)
res, i, samples = {}, 0, []
for name, v in sets.items():
    a = dict(n=len(v), closed=0, rag=0, rag_abstain=0, recall_at5=0)
    for q, gold in v:
        t1 = tok.decode(list(o1[i].outputs[0].token_ids), skip_special_tokens=True); t2 = tok.decode(list(o2[i].outputs[0].token_ids), skip_special_tokens=True)
        a['closed'] += any(norm(g) in norm(t1) for g in gold); a['rag'] += any(norm(g) in norm(t2) for g in gold); a['rag_abstain'] += bool(ABST.search(t2))
        a['recall_at5'] += any(norm(g) in norm(p) for p, _, _ in hits[i] for g in gold)
        if len(samples) < 40 and i % 10 == 0: samples.append(dict(set=name, q=q, gold=gold[:2], closed=t1[:160], rag=t2[:200]))
        i += 1
    res[name] = {k: (round(100 * x / a['n'], 1) if k != 'n' else x) for k, x in a.items()}
json.dump(dict(results=res, samples=samples), open(OUT, 'w'), indent=1, ensure_ascii=False); print('RAG_EVAL', json.dumps(res))
