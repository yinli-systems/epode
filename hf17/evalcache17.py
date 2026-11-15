"""Caches for repeated lm-eval runs on our checkpoints (2026-11-15): both depend only on the task files, the few-shot
seed and the tokenizer, never on the model, so every checkpoint rebuilt and re-tokenised the same MMLU / MMLU-Pro
prompts (about 5-7 minutes per evaluation).
  requests  lm-eval's own cache_requests, in a directory keyed by lm-eval version + task-file contents + seed; only for
            full runs (no --limit, no --shard: lm-eval's cache key ignores both). Must be set before lm_eval is imported
            (lm_eval.caching.cache reads LM_HARNESS_CACHE_PATH at import).
  tokens    TokCache: _encode_pair results per (context, continuation), context ids stored once per context
            (numpy int32), one file per task spec, keyed by tokenizer file + BOS flag. Values returned are exactly what
            HFLM._encode_pair computed on the first run (checked item by item by evalcache17_check.py).
Lives in hf17/ on the pods (next to lm_eval17.py); repo copy in hf17/evalcache17.py."""
import hashlib, os, pickle, glob
import numpy as np
from importlib.metadata import version
ROOT = '/opt/t18/evalcache'
def _h(*parts):
    m = hashlib.blake2b(digest_size=16)
    for p in parts: m.update(p.encode('utf-8', 'surrogatepass')); m.update(b'\x1f')
    return m.hexdigest()
def tasks_digest(task_dir):
    m = hashlib.blake2b(digest_size=8)
    for f in sorted(glob.glob(task_dir + '/**/*', recursive=True)):
        if os.path.isfile(f): m.update(f.encode()); m.update(open(f, 'rb').read())
    return m.hexdigest()
def request_cache_dir(task_dir, seed):
    d = f"{ROOT}/requests/{version('lm_eval')}-{tasks_digest(task_dir)}-seed{seed}"
    os.makedirs(d, exist_ok=True); return d
class TokCache:
    def __init__(self, tokenizer_file, add_bos, name):
        key = hashlib.md5(open(tokenizer_file, 'rb').read()).hexdigest()[:12] + ('-bos' if add_bos else '-nobos')
        os.makedirs(f'{ROOT}/tokens/{key}', exist_ok=True)
        self.path = f'{ROOT}/tokens/{key}/{name}.pkl'; self.ctx, self.pair, self.dirty, self.hits, self.miss = {}, {}, False, 0, 0
        if os.path.exists(self.path):
            with open(self.path, 'rb') as f: self.ctx, self.pair = pickle.load(f)
    def get(self, context, continuation, fn):
        hp = _h(context, continuation); v = self.pair.get(hp)
        if v is not None:
            self.hits += 1; ch, cont = v; return self.ctx[ch].tolist(), cont.tolist()
        self.miss += 1; c, k = fn(context, continuation); ch = _h(context)
        self.ctx.setdefault(ch, np.asarray(c, dtype=np.int32)); self.pair[hp] = (ch, np.asarray(k, dtype=np.int32)); self.dirty = True
        return c, k
    def save(self):
        if not self.dirty: return
        tmp = f'{self.path}.tmp{os.getpid()}'
        with open(tmp, 'wb') as f: pickle.dump((self.ctx, self.pair), f, protocol=5)
        os.replace(tmp, self.path); self.dirty = False
def batch_ok(key=None, batch=None):
    """Largest batch that ran without OOM, per spec + memory fraction (json in ROOT); read with no args, write with both."""
    import json
    f = f'{ROOT}/batch_ok.json'
    try: d = json.load(open(f))
    except Exception: d = {}
    if key is None: return d
    d[key] = batch; os.makedirs(ROOT, exist_ok=True); tmp = f'{f}.tmp{os.getpid()}'; json.dump(d, open(tmp, 'w'), indent=1); os.replace(tmp, f)
