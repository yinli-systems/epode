"""The 50 everyday prompts on this laptop: greedy and sampled for every prompt in one batch of 100 sequences.
usage: run50.py weights.q8.pt name out.jsonl [first_n]"""
import json, sys, time, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from saga_local import Saga
w, name, outp = sys.argv[1], sys.argv[2], sys.argv[3]; n = int(sys.argv[4]) if len(sys.argv) > 4 else None
P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prompts50.json')))[:n]
t0 = time.time(); m = Saga(w); print(f'loaded in {time.time() - t0:.1f} s; meta {m.meta}', flush=True)
prompts = [p['prompt'] for p in P] * 2; sample = [False] * len(P) + [True] * len(P)
texts, st = m.generate(prompts, sample, log=lambda s: print(s, flush=True))
with open(outp, 'w') as f:
    for i, p in enumerate(P):
        f.write(json.dumps(dict(model=name, id=p['id'], cat=p['cat'], prompt=p['prompt'], greedy=texts[i], sampled=texts[len(P) + i]), ensure_ascii=False) + '\n')
st['total_s'] = round(time.time() - t0, 1); st['mps_GB'] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
print('RUN50_DONE', name, json.dumps(st), flush=True)
