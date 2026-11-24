"""Shared RAG pieces: e5 dense retriever over DIR/{passages.jsonl, emb.f16.npy} (GPU matmul) and the prompt template used
for both training and serving."""
import json, numpy as np, torch
E5 = '/opt/epodebench_research_20261123/v04/models/multilingual-e5-small'
class Retriever:
    def __init__(s, D='/opt/saga_loop/rag', device='cuda'):
        from transformers import AutoTokenizer, AutoModel
        s.P = [json.loads(l) for l in open(f'{D}/passages.jsonl')]
        s.E = torch.from_numpy(np.load(f'{D}/emb.f16.npy', mmap_mode='r')[:len(s.P)].copy()).to(device)
        s.tok = AutoTokenizer.from_pretrained(E5); s.m = AutoModel.from_pretrained(E5, torch_dtype=torch.float16).to(device).eval(); s.dev = device
    @torch.no_grad()
    def embed(s, qs):
        out = []
        for i in range(0, len(qs), 512):
            x = s.tok(['query: ' + q for q in qs[i:i + 512]], max_length=96, truncation=True, padding=True, return_tensors='pt').to(s.dev)
            h = s.m(**x).last_hidden_state; a = x['attention_mask'].unsqueeze(-1).to(h.dtype)
            out.append(torch.nn.functional.normalize((h * a).sum(1) / a.sum(1), dim=-1))
        return torch.cat(out)
    @torch.no_grad()
    def search(s, qs, k=5):
        q = s.embed(qs); res = []
        for i in range(0, len(q), 256):
            sc = q[i:i + 256] @ s.E.T; v, ix = sc.topk(k, dim=1)
            res += [[(s.P[j]['t'], s.P[j]['u'], float(vv)) for j, vv in zip(r.tolist(), w.tolist())] for r, w in zip(ix, v)]
        return res
def rag_prompt(question, passages, zh=False):
    head = '以下是检索到的参考资料（不一定都相关）：' if zh else 'Reference passages retrieved for you (some may be irrelevant):'
    body = '\n\n'.join(f'[{i + 1}] {p}' for i, p in enumerate(passages))
    tail = '问题：' if zh else 'Question: '
    return f'{head}\n\n{body}\n\n{tail}{question}'
