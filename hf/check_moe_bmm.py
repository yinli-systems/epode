"""Parity and speed of the batched-matmul MoE path (MOE_BMM_MAX) against the per-expert loop, on real prompts.
usage: check_moe_bmm.py <hf_dir>       (needs a GPU; GSM8K test questions from the HF cache as varied prompts)
"""
import sys, time, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
p = sys.argv[1]
tok = PreTrainedTokenizerFast.from_pretrained(p)
model = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
mod = sys.modules[type(model).__module__]
qs = [r['question'] for r in load_dataset('openai/gsm8k', 'main', split='test')]


def batch(n, off=0):
    seqs = [[0] + tok.encode('Question: ' + q + '\nAnswer:', add_special_tokens=False) for q in qs[off:off + n]]
    T = max(map(len, seqs)); ids = torch.zeros(n, T, dtype=torch.long); att = torch.zeros(n, T, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s); att[i, T - len(s):] = 1
    return ids.cuda(), att.cuda()


ids, att = batch(16)
with torch.no_grad():
    mod.MOE_BMM_MAX = 0; ref = model(input_ids=ids, attention_mask=att).logits.float()
    mod.MOE_BMM_MAX = 10 ** 9; new = model(input_ids=ids, attention_mask=att).logits.float()
m = att.bool()
d = (ref - new).abs()[m]
print('PARITY logits max abs diff %.4f mean %.5f, argmax agree %.4f' % (d.max(), d.mean(), (ref.argmax(-1) == new.argmax(-1))[m].float().mean()), flush=True)
g = {}
for name, v in (('loop', 0), ('bmm', 16384)):
    mod.MOE_BMM_MAX = v
    o = model.generate(ids, attention_mask=att, max_new_tokens=64, do_sample=False, eos_token_id=0, pad_token_id=0)
    g[name] = o[:, ids.shape[1]:]
same = (g['loop'] == g['bmm']).all(-1).float().mean().item()
first_diff = [(r != n).nonzero()[0].item() if (r != n).any() else 64 for r, n in zip(g['loop'], g['bmm'])]
print('PARITY greedy 64 tokens identical for %.0f%% of 16 prompts; first differing position %s' % (100 * same, first_diff), flush=True)
for name, v in (('loop', 0), ('bmm', 16384)):
    mod.MOE_BMM_MAX = v
    for B in ((64,) if name == 'loop' else (64, 128, 192)):
        x, a = batch(B, 100)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
        model.generate(x, attention_mask=a, max_new_tokens=128, min_new_tokens=128, do_sample=False, eos_token_id=0, pad_token_id=0)
        torch.cuda.synchronize(); dt = time.time() - t
        print('SPEED %s batch %d x 128 new tokens (prompt %d): %.1f s, %.0f tok/s, peak %.1f GiB' % (name, B, x.shape[1], dt, B * 128 / dt, torch.cuda.max_memory_allocated() / 2**30), flush=True)
