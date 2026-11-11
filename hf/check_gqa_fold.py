"""CPU FP32 check of the folded grouped-query attention (GQA_FOLD) against enable_gqa: logits of left-padded prompts
(both mask paths, global and sliding-window layers), and one decode step with a KV cache."""
import os, sys, shutil, tempfile, torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
torch.set_num_threads(16)
p, code = sys.argv[1], sys.argv[2]                       # weights folder, candidate modeling_epode.py
d = tempfile.mkdtemp()
for f in os.listdir(p):
    if f != 'modeling_epode.py':
        os.symlink(f'{p}/{f}', f'{d}/{f}')
shutil.copy(code, f'{d}/modeling_epode.py')
tok = PreTrainedTokenizerFast.from_pretrained(d)
model = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True, dtype=torch.float32).eval()
mod = sys.modules[type(model).__module__]
texts = ['The quick brown fox jumps over the lazy dog. ' * 30, 'Photosynthesis converts light energy into chemical energy.']
seqs = [[0] + tok.encode(t, add_special_tokens=False) for t in texts]
T = max(map(len, seqs)); ids = torch.zeros(len(seqs), T, dtype=torch.long); att = torch.zeros_like(ids)
for i, s in enumerate(seqs):
    ids[i, T - len(s):] = torch.tensor(s); att[i, T - len(s):] = 1
print('prompt length', T, '(sliding window', model.config.window, ')', flush=True)
out = {}
with torch.no_grad():
    for fold in (False, True):
        mod.GQA_FOLD = fold
        o = model(input_ids=ids, attention_mask=att, use_cache=True)
        nxt = o.logits[:, -1:].argmax(-1)
        o2 = model(input_ids=nxt, attention_mask=torch.cat([att, torch.ones_like(nxt)], 1), past_key_values=o.past_key_values, use_cache=True)
        out[fold] = (o.logits, o2.logits)
m = att.bool()
a = (out[False][0] - out[True][0]).abs()[m]; b = (out[False][1] - out[True][1]).abs()
print('GQA_FOLD prefill logits max abs diff %.2e, decode step max abs diff %.2e, argmax agree %.4f' % (a.max(), b.max(), (out[False][0].argmax(-1) == out[True][0].argmax(-1))[m].float().mean()), flush=True)
