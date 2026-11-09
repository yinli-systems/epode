"""Tokenizer choice for the 7B: bytes per token on held-out text of every domain, for our BPEs and public tokenizers,
plus the head cost each vocabulary adds. usage: tok_study17.py <out.json>"""
import glob, json, os, sys
from tokenizers import Tokenizer
import tiktoken
H = '/opt/keyframe-v12-20261106/tok/heldout'
enc = {}
for f in sorted(glob.glob('/opt/keyframe-v12-20261106/tok/bpe*.json')):
    t = Tokenizer.from_file(f); enc[os.path.basename(f)[:-5]] = (t.get_vocab_size(), lambda xs, t=t: [len(e.ids) for e in t.encode_batch(xs, add_special_tokens=False)])
for name in ('cl100k_base', 'o200k_base'):
    e = tiktoken.get_encoding(name); enc[name] = (e.n_vocab, lambda xs, e=e: [len(x) for x in e.encode_ordinary_batch(xs, num_threads=32)])
for repo in ('Qwen/Qwen3-8B', 'deepseek-ai/DeepSeek-V3'):
    try:
        t = Tokenizer.from_pretrained(repo); enc[repo.split('/')[1]] = (t.get_vocab_size(), lambda xs, t=t: [len(e.ids) for e in t.encode_batch(xs, add_special_tokens=False)])
    except Exception as ex: print('skip', repo, ex)
res = {}
for f in sorted(glob.glob(f'{H}/*.jsonl')):
    xs = [json.loads(l) for l in open(f)][:4000]; by = sum(len(x.encode()) for x in xs)
    res[os.path.basename(f)[:-6]] = {k: round(by / sum(fn(xs)), 3) for k, (v, fn) in enc.items()}
res['_vocab'] = {k: v for k, (v, _) in enc.items()}
json.dump(res, open(sys.argv[1], 'w'), indent=1); print('STUDY_DONE', json.dumps(res))
