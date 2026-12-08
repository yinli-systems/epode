"""Greedy generations on GSM8K test (same 2-shot prompt as training) for several models: accuracy, clean stop rate,
repetition rate, length; dumps the first examples side by side."""
import json, os, re, sys
os.environ['EPODE_MOE_GROUPED'] = '0'
import torch, pandas as pd                                   # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

models, N, out = sys.argv[1].split(','), int(sys.argv[2]), sys.argv[3]
root = '/opt/hf_home/hub/datasets--gsm8k'
pq = lambda s: [os.path.join(r, f) for r, _, fs in os.walk(root) for f in fs if f.startswith(s) and f.endswith('.parquet')][0]
tr, te = pd.read_parquet(pq('train')), pd.read_parquet(pq('test'))
shots = ''.join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in zip(tr.question[:2], tr.answer[:2]))
items = list(zip(te.question[:N], te.answer[:N]))
res = {}
for mp in models:
    tok = AutoTokenizer.from_pretrained(mp, trust_remote_code=True); tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(mp, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
    mod = sys.modules[type(model).__module__]
    for k, v in dict(FAST_GEN=False, FUSED_PREFILL=True, MOE_FUSED=True, FUSED_STEP=False, MOE_BMM_MAX=0).items():
        setattr(mod, k, v)
    rows = []
    for i in range(0, N, 16):
        b = items[i:i + 16]
        enc = tok([shots + f"Question: {q}\nAnswer:" for q, _ in b], return_tensors='pt', padding=True).to('cuda')
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=320, do_sample=False, pad_token_id=tok.pad_token_id or 0)
        for (q, a), t in zip(b, tok.batch_decode(g[:, enc.input_ids.size(1):], skip_special_tokens=True)):
            cut = t.find('\n\nQuestion:'); stop = cut >= 0; t = t[:cut] if stop else t
            gold = a.split('####')[-1].strip().replace(',', '')
            m = re.search(r'####\s*(-?[\d,\.]+)', t)
            nums = re.findall(r'-?\d[\d,]*\.?\d*', t)
            pred = (m.group(1) if m else (nums[-1] if nums else '')).replace(',', '').rstrip('.')
            w = t.split(); gr = [tuple(w[j:j + 4]) for j in range(len(w) - 3)]
            rep = len(gr) >= 8 and len(set(gr)) / len(gr) < 0.5
            rows.append(dict(q=q, gold=gold, text=t, ok=pred == gold, stop=stop, fmt=bool(m), rep=rep, nw=len(w)))
    n = len(rows)
    res[mp] = dict(acc=sum(r['ok'] for r in rows) / n, stop=sum(r['stop'] for r in rows) / n, fmt=sum(r['fmt'] for r in rows) / n,
                   rep=sum(r['rep'] for r in rows) / n, words=sum(r['nw'] for r in rows) / n, rows=rows)
    print(mp, {k: round(v, 3) for k, v in res[mp].items() if k != 'rows'}, flush=True)
    del model; torch.cuda.empty_cache()
json.dump(res, open(out, 'w'), indent=1)
print('GEN_DONE')
