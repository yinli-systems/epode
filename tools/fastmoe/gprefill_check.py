#!/usr/bin/env python3
"""GraphPrefill (hf/serve_epode.py, round 3d) against the engine's eager prefill, on real text (GSM8K train questions with
answers) at several prompt lengths: K/V written to the row, first token, 32 greedy decode steps after it, and the wall time
of one admission (host + GPU, what a running decode batch waits for). Positive control: eager against eager (second run)
must be identical. Also a batch of 3 prompts admitted together (rows 0-2) against each prompt alone.
usage: gprefill_check.py <port dir> <ckpt.f16.pt>"""
import json, statistics, sys, time
sys.path.insert(0, sys.argv[1]); import modeling_epode as ME   # noqa: F401
R = '/opt/keyframe-v12-20261106'; sys.path.insert(1, R)
import torch
torch.backends.cuda.enable_cudnn_sdp(False)
import lm_eval17, serve_epode as SE
from datasets import load_dataset
from transformers import PreTrainedTokenizerFast

tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
ds = load_dataset('openai/gsm8k', 'main', split='train')
text = '\n\n'.join(r['question'] + '\n' + r['answer'] for r in ds.select(range(300)))
TOK = [0] + tok(text, add_special_tokens=False)['input_ids']
m = lm_eval17.build_direct(sys.argv[2], R + '/kf7b65_cfg.json').eval()
E = SE.Engine(m, 64, 4352, 8192, chunk=8192, gprefill=True)
GP = E.gp


def admit(prompts, graph, steps=32):
    """admit prompts into rows 0.. (one prefill call), decode `steps` tokens; returns gens, KV rows (layer 0, 12, 23), ms"""
    E.gp = GP if graph else None
    reqs = [SE.Req(p, 10 ** 6, True, lambda x: None) for p in prompts]
    torch.cuda.synchronize(); t = time.perf_counter()
    with torch.no_grad():
        E.prefill(reqs)
    torch.cuda.synchronize(); ms = 1000 * (time.perf_counter() - t)
    kv = [(E.k[li][i, :, :len(p)].float().clone(), E.v[li][i, :, :len(p)].float().clone()) for i, p in enumerate(prompts) for li in (0, 12, 23)]
    with torch.no_grad():
        for _ in range(steps):
            E.decode()
    gens = [list(r.gen) for r in reqs]
    E.free(list(range(E.n)))
    return gens, kv, ms


def rel(a, b):
    return max(float((x - y).abs().max() / y.abs().max().clamp(min=1e-6)) for (x, _), (y, _) in zip(a, b)), \
           max(float((x - y).abs().max() / y.abs().max().clamp(min=1e-6)) for (_, x), (_, y) in zip(a, b))


res = {}
off = 0
for n in (32, 100, 256, 257, 512, 1000, 2048, 3584):
    p = TOK[off:off + n]; p[0] = 0; off += 37
    g_e, kv_e, _ = admit([p], False)
    g_e2, kv_e2, _ = admit([p], False)
    g_g, kv_g, _ = admit([p], True)
    ctrl = g_e == g_e2 and rel(kv_e2, kv_e) == (0.0, 0.0)
    te = [admit([p], False, 0)[2] for _ in range(6)][1:]
    tg = [admit([p], True, 0)[2] for _ in range(6)][1:]
    first_div = next((j for j, (x, y) in enumerate(zip(g_g[0], g_e[0])) if x != y), None)
    res[n] = dict(control_identical=ctrl, first_equal=g_g[0][0] == g_e[0][0], gen_first_divergence=first_div,
                  kv_rel_max=rel(kv_g, kv_e), eager_ms=round(statistics.median(te), 2), graph_ms=round(statistics.median(tg), 2))
    print('GPREFILL n=%d %s' % (n, json.dumps(res[n])), flush=True)

ps = [TOK[5000 + 600 * i: 5000 + 600 * i + L] for i, L in enumerate((300, 512, 140))]
for q in ps:
    q[0] = 0
solo = [admit([q], False)[0][0] for q in ps]
bat = admit(ps, True)[0]
print('GPREFILL_BATCH3 rows identical to eager solo: %s; first divergence %s' % (
    [a == b for a, b in zip(bat, solo)], [next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None) for a, b in zip(bat, solo)]), flush=True)
ok = all(r['control_identical'] for r in res.values()) and all(r['first_equal'] for r in res.values())
print('GPREFILL_OK' if ok else 'GPREFILL_FAIL', flush=True)
