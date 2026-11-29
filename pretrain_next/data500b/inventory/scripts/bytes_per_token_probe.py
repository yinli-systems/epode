# READ-ONLY probe (run on a pod via ssh stdin): bytes of text per bpe65536_r1 token, from the first ~N docs of some jsonl files.
import json, sys, time
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
base = '/workspace/saga_loop/old_ckpt/opt/saga_loop/data/'
files = sys.argv[1:]
for f in files:
    docs = []; nb = 0
    with open(base + f, 'rb') as fh:
        for line in fh:
            try: t = json.loads(line)
            except Exception: continue
            t = t.get('text') or t.get('content') or ''
            if not t: continue
            docs.append(t); nb += len(t.encode())
            if len(docs) >= 3000 or nb > 12_000_000: break
    n = sum(len(e.ids) for e in tok.encode_batch(docs, add_special_tokens=False))
    print(f'{f}\tdocs={len(docs)}\tbytes={nb}\ttokens={n}\tbytes_per_token={nb / n:.3f}', flush=True)
