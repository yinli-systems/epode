"""Positive control for evalcache17 (2026-11-15, CPU only): builds the MMLU and MMLU-Pro 5-shot requests twice with
lm-eval's cache_requests (fresh, then from the cache) and compares every instance's arguments; then encodes every
(context, continuation) pair with HFLM's own tok_encode/_encode_pair and through TokCache (written, reloaded from disk)
and compares the token ids item by item. Uses a throwaway cache root. Prints EVALCACHE_CHECK_OK or _FAIL."""
import os, sys, time, shutil
sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17')
import evalcache17
evalcache17.ROOT = '/opt/t18/evalcache_check'; shutil.rmtree(evalcache17.ROOT, ignore_errors=True)
R = '/opt/keyframe-v12-20261106'
os.environ['LM_HARNESS_CACHE_PATH'] = evalcache17.request_cache_dir(R + '/evals17/tasks', 1234)
from transformers import PreTrainedTokenizerFast
from lm_eval.tasks import TaskManager, get_task_dict
from lm_eval.models.huggingface import HFLM
from lm_eval.api.model import TemplateLM
tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
class D: pass
d = D(); d.tokenizer = tok; d.add_bos_token = True; d.backend = 'causal'; d.prefix_token_id = tok.bos_token_id; d.custom_prefix_token_id = None
D.tok_encode = HFLM.tok_encode; D._encode_pair = TemplateLM._encode_pair
def leaves(x):
    for v in x.values(): yield from (leaves(v) if isinstance(v, dict) else [v])
def build(group, cache):
    tm = TaskManager(include_path=R + '/evals17/tasks'); out = []
    for t in leaves(get_task_dict([group], tm)):
        t.set_config(key='num_fewshot', value=5); t.set_fewshot_seed(seed=1234)
        t.build_all_requests(limit=None, rank=0, world_size=1, cache_requests=cache)
        out += [(t.config.task, i.doc_id, i.idx, i.arguments) for i in t.instances]
    return out
bad = 0
for group in ('mmlu', 'leaderboard_mmlu_pro'):
    t0 = time.time(); a = build(group, True); t1 = time.time(); b = build(group, True); t2 = time.time()
    same = a == b; bad += not same
    print(f'REQ {group}: {len(a)} instances, fresh {t1-t0:.0f} s, from cache {t2-t1:.0f} s, identical {same}', flush=True)
    pairs = [x[3] for x in a]
    t3 = time.time(); ref = [d._encode_pair(c, k) for c, k in pairs]; t4 = time.time()
    tc = evalcache17.TokCache(R + '/tok17/bpe65536_r1.json', True, group)
    first = [tc.get(c, k, d._encode_pair) for c, k in pairs]; tc.save()
    tc2 = evalcache17.TokCache(R + '/tok17/bpe65536_r1.json', True, group)
    t5 = time.time(); second = [tc2.get(c, k, d._encode_pair) for c, k in pairs]; t6 = time.time()
    ok = all(list(r[0]) == list(s[0]) and list(r[1]) == list(s[1]) for r, s in zip(ref, second)) and tc2.miss == 0
    ok = ok and all(list(r[0]) == list(f[0]) and list(r[1]) == list(f[1]) for r, f in zip(ref, first))
    bad += not ok
    print(f'TOK {group}: {len(pairs)} pairs, tokenise {t4-t3:.0f} s, from cache {t6-t5:.0f} s, hits {tc2.hits} misses {tc2.miss}, identical {ok}, file {os.path.getsize(tc2.path)/1e6:.0f} MB', flush=True)
print('EVALCACHE_CHECK_OK' if not bad else 'EVALCACHE_CHECK_FAIL')
