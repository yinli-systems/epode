"""CPU FP32 check of the dense decode MoE path (MOE_DENSE_MAX) against the per-expert loop: prefill logits of a short
left-padded batch (few enough tokens that the dense path takes the whole prefill) and two cached decode steps."""
import os, sys, shutil, tempfile, torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
torch.set_num_threads(32)
p, code = sys.argv[1], sys.argv[2]
d = tempfile.mkdtemp()
for f in os.listdir(p):
    if f != 'modeling_epode.py':
        os.symlink(f'{p}/{f}', f'{d}/{f}')
shutil.copy(code, f'{d}/modeling_epode.py')
tok = PreTrainedTokenizerFast.from_pretrained(d)
model = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True, dtype=torch.float32).eval()
mod = sys.modules[type(model).__module__]
texts = ['The mitochondrion is the powerhouse of the cell because', 'In 1969, the first humans to walk on the Moon were',
         'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n', 'La capitale de la France est']
seqs = [[0] + tok.encode(t, add_special_tokens=False) for t in texts]
T = max(map(len, seqs)); ids = torch.zeros(len(seqs), T, dtype=torch.long); att = torch.zeros_like(ids)
for i, s in enumerate(seqs):
    ids[i, T - len(s):] = torch.tensor(s); att[i, T - len(s):] = 1
print('batch', ids.shape, 'tokens', int(att.sum()), flush=True)
out = {}
with torch.no_grad():
    for name, dense, bmm in (('loop', 0, 0), ('dense', 10 ** 9, 0)):
        mod.MOE_DENSE_MAX, mod.MOE_BMM_MAX = dense, bmm
        o = model(input_ids=ids, attention_mask=att, use_cache=True); logs = [o.logits]
        a, pkv, nxt = att, o.past_key_values, o.logits[:, -1:].argmax(-1)
        for _ in range(2):
            a = torch.cat([a, torch.ones_like(nxt)], 1)
            o = model(input_ids=nxt, attention_mask=a, past_key_values=pkv, use_cache=True); logs.append(o.logits); pkv = o.past_key_values
            nxt = o.logits[:, -1:].argmax(-1)
        out[name] = logs
m = att.bool()
pre = (out['loop'][0] - out['dense'][0]).abs()[m]
dec = max((x - y).abs().max().item() for x, y in zip(out['loop'][1:], out['dense'][1:]))
agree = (out['loop'][0].argmax(-1) == out['dense'][0].argmax(-1))[m].float().mean().item()
print('MOE_DENSE prefill logits max abs diff %.2e (mean %.2e), decode steps max diff %.2e, argmax agree %.4f' % (pre.max(), pre.mean(), dec, agree), flush=True)
