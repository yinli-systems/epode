"""Build the RAG knowledge base: passages (~120 words) from Nemotron-CC High-Quality web docs + SQuAD Wikipedia paragraphs,
embedded with multilingual-e5-small (zh+en, cross-lingual) on GPU. Writes DIR/passages.jsonl, DIR/emb.f16.npy
usage: rag_build.py DIR N_DOCS"""
import glob, json, os, sys, re, numpy as np, torch
import pyarrow.parquet as pq
from multiprocessing import Pool
D, ND = sys.argv[1], int(sys.argv[2]); os.makedirs(D, exist_ok=True)
E5 = '/opt/epodebench_research_20261123/v04/models/multilingual-e5-small'
def chunks(t):
    w = t.split(); out = []
    for i in range(0, len(w), 110):
        c = ' '.join(w[i:i + 130])
        if len(c) > 200: out.append(c)
        if len(out) >= 12: break
    return out
def part(p):
    tb = pq.read_table(p, columns=['text', 'metadata']).slice(0, ND // 20)
    res = []
    for t, m in zip(tb.column('text').to_pylist(), tb.column('metadata').to_pylist()):
        url = ''
        try: url = json.loads(m).get('url', '') if isinstance(m, str) else (m or {}).get('url', '')
        except Exception: pass
        res += [(c, url) for c in chunks(t)]
    return res
if not os.path.exists(f'{D}/passages.jsonl'):
    ps = sorted(glob.glob('/opt/data40/nemo_hq/raw/High-Quality/part_*.parquet'))
    with Pool(20) as pool: allp = [x for r in pool.map(part, ps) for x in r]
    from datasets import load_dataset
    for ctx, title in dict.fromkeys(zip(load_dataset('rajpurkar/squad', split='train')['context'], load_dataset('rajpurkar/squad', split='train')['title'])): allp.append((ctx, 'wiki:' + title))
    with open(f'{D}/passages.jsonl', 'w') as f:
        for c, u in allp: f.write(json.dumps({'t': c, 'u': u}, ensure_ascii=False) + '\n')
    print('PASSAGES', len(allp), flush=True)
texts = [json.loads(l)['t'] for l in open(f'{D}/passages.jsonl')]
from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained(E5); m = AutoModel.from_pretrained(E5, torch_dtype=torch.float16).cuda().eval()
emb = np.lib.format.open_memmap(f'{D}/emb.f16.npy', mode='w+', dtype=np.float16, shape=(len(texts), m.config.hidden_size))
B = 1024
with torch.no_grad():
    for i in range(0, len(texts), B):
        x = tok(['passage: ' + t for t in texts[i:i + B]], max_length=192, truncation=True, padding=True, return_tensors='pt').to('cuda')
        h = m(**x).last_hidden_state; a = x['attention_mask'].unsqueeze(-1).to(h.dtype)
        e = torch.nn.functional.normalize((h * a).sum(1) / a.sum(1), dim=-1)
        emb[i:i + len(e)] = e.cpu().numpy()
        if i % (B * 500) == 0: print('EMB', i, len(texts), flush=True)
emb.flush(); print('RAG_BUILD_DONE', len(texts), flush=True)
