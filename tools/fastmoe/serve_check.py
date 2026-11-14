#!/usr/bin/env python3
"""Positive control for hf/serve_epode.py: greedy outputs of the server against EpodeForCausalLM.generate on the same
prompts (GSM8K test questions, 64 new tokens, ignore EOS; plus 4 prompts of ~3,000 tokens, 32 new tokens, which a
server with --chunk prefills in several chunks). Solo requests must equal generate() token for token (same
prefill shape, same decoder); 32 concurrent requests (several batch buckets, rows joining and leaving) are compared too.
usage: serve_check.py <port dir> <ckpt.f16.pt> <server port>"""
import asyncio, json, sys
import aiohttp, torch
sys.path.insert(0, sys.argv[1]); import modeling_epode as ME
R = '/opt/keyframe-v12-20261106'; sys.path.insert(1, R)
torch.cuda.set_per_process_memory_fraction(0.25); torch.backends.cuda.enable_cudnn_sdp(False)
import lm_eval17
from datasets import load_dataset
from transformers import PreTrainedTokenizerFast
tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
qs = ['Question: ' + r['question'] + '\nAnswer:' for r in load_dataset('openai/gsm8k', 'main', split='test')][:32]
URL = 'http://127.0.0.1:%s/v1/completions' % sys.argv[3]
N = 64

PIDS = {}

async def ask(session, q, n):
    async with session.post(URL, json={'prompt': q, 'max_tokens': n, 'temperature': 0, 'ignore_eos': True}) as r:
        d = await r.json()
        PIDS[q] = d.get('prompt_token_ids')
        return d['choices'][0]['token_ids']

ds = load_dataset('openai/gsm8k', 'main', split='train')
LONG = []                                                       # ~3,000-token prompts: chunked prefill when the server has --chunk
for k in range(4):
    t = '\n\n'.join(r['question'] + '\n' + r['answer'] for r in ds.select(range(40 * k, 40 * k + 40)))
    LONG.append(tok.decode(tok(t, add_special_tokens=False)['input_ids'][:3000]) + '\n\nQuestion: ' + qs[k][len('Question: '):])

async def main():
    async with aiohttp.ClientSession() as s:
        solo = [await ask(s, q, N) for q in qs[:8]]
        conc = await asyncio.gather(*[ask(s, q, N - 3 * (i % 5)) for i, q in enumerate(qs)])
        long_ = [await ask(s, q, 32) for q in LONG]
    return solo, conc, long_

solo, conc, long_ = asyncio.run(main())
model = lm_eval17.build_direct(sys.argv[2], R + '/kf7b65_cfg.json').eval()
ref = []
with torch.no_grad():
    for q in qs:
        ids = torch.tensor([[0] + tok(q, add_special_tokens=False)['input_ids']], device='cuda')
        o = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=N, do_sample=False, pad_token_id=0, eos_token_id=None)
        ref.append(o[0, ids.size(1):].tolist())
    for q in LONG:
        ids = torch.tensor([[0] + tok(q, add_special_tokens=False)['input_ids']], device='cuda')
        o = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=32, do_sample=False, pad_token_id=0, eos_token_id=None)
        ref.append(o[0, ids.size(1):].tolist())
ref_long = ref[len(qs):]; ref = ref[:len(qs)]
long_diff = [next((j for j, (x, y) in enumerate(zip(g, r)) if x != y), None) for g, r in zip(long_, ref_long)]
same_solo = sum(a == b for a, b in zip(solo, ref[:8]))
same_conc = sum(c == r[:len(c)] for c, r in zip(conc, ref))
prefix = [next((j for j, (x, y) in enumerate(zip(c, r)) if x != y), len(c)) for c, r in zip(conc, ref)]
same_prompt = sum(PIDS.get(q) == [0] + tok(q, add_special_tokens=False)['input_ids'] for q in qs)
print('SERVE_CHECK_TOKENS prompt0 server %s ref %s; prompt ids equal %d of %d' % (solo[0][:10], ref[0][:10], same_prompt, len(qs)), flush=True)
# audit: at the first token where the server differs from generate(), the reference logits (full forward over prompt +
# reference prefix, the scoring path): top-1 vs top-2 margin and the gap between the two chosen tokens
def margins(q, ref_toks, got, j):
    ids = torch.tensor([[0] + tok(q, add_special_tokens=False)['input_ids'] + ref_toks[:j]], device='cuda')
    with torch.no_grad():
        lg = model(ids).logits[0, -1].float()
    t2 = lg.topk(2)
    return dict(pos=j, top12_margin=round((t2.values[0] - t2.values[1]).item(), 4), chosen_gap=round((lg[ref_toks[j]] - lg[got[j]]).item(), 4),
                server_token_rank=int((lg > lg[got[j]]).sum()))
audit = []
for name, outs, refs, qq in (('solo', solo, ref[:8], qs[:8]), ('concurrent', conc, ref, qs), ('long', long_, ref_long, LONG)):
    for q, g, r in zip(qq, outs, refs):
        j = next((k for k, (x, y) in enumerate(zip(g, r)) if x != y), None)
        if j is not None:
            audit.append(dict(kind=name, **margins(q, r, g, j)))
# noise scale: top-1 / top-2 margins over all reference positions of 8 prompts (how often a margin is this small)
allm = []
for q, r in zip(qs[:8], ref[:8]):
    ids = torch.tensor([[0] + tok(q, add_special_tokens=False)['input_ids'] + r], device='cuda')
    with torch.no_grad():
        lg = model(ids).logits[0, -len(r) - 1:-1].float()
    t2 = lg.topk(2, -1).values
    allm += (t2[:, 0] - t2[:, 1]).tolist()
allm.sort()
print('SERVE_AUDIT', json.dumps(dict(diverging=audit, margin_quantiles={k: round(allm[int(k / 100 * (len(allm) - 1))], 4) for k in (1, 5, 10, 50)},
                                     positions=len(allm))), flush=True)
print('SERVE_CHECK_LONG first diff of 4 prompts of ~3,000 tokens (None = 32 tokens identical): %s' % long_diff, flush=True)
print('SERVE_CHECK', json.dumps(dict(solo_identical=same_solo, solo_n=8, long_identical=sum(x is None for x in long_diff), concurrent_identical=same_conc, concurrent_n=len(conc),
                                     concurrent_first_diff=prefix, lengths=[len(c) for c in conc])), flush=True)
print('SERVE_CHECK_DONE', flush=True)
