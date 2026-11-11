"""Exactness of the batched-matmul MoE path: the same comparison as check_moe_bmm.py with FP32 weights, where bf16
rounding no longer hides a wrong token-to-expert assignment (a real bug gives O(1) differences, rounding gives ~1e-4)."""
import sys, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
p = sys.argv[1]
tok = PreTrainedTokenizerFast.from_pretrained(p)
model = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=torch.float32).cuda().eval()
mod = sys.modules[type(model).__module__]
qs = [r['question'] for r in load_dataset('openai/gsm8k', 'main', split='test')][:8]
seqs = [[0] + tok.encode('Question: ' + q + '\nAnswer:', add_special_tokens=False) for q in qs]
T = max(map(len, seqs)); ids = torch.zeros(len(seqs), T, dtype=torch.long); att = torch.zeros_like(ids)
for i, s in enumerate(seqs):
    ids[i, T - len(s):] = torch.tensor(s); att[i, T - len(s):] = 1
ids, att = ids.cuda(), att.cuda()
torch.backends.cuda.matmul.allow_tf32 = False
with torch.no_grad():
    mod.MOE_BMM_MAX = 0; ref = model(input_ids=ids, attention_mask=att).logits
    mod.MOE_BMM_MAX = 10 ** 9; new = model(input_ids=ids, attention_mask=att).logits
m = att.bool(); d = (ref - new).abs()[m]
print('FP32 logits max abs diff %.2e mean %.2e, argmax agree %.4f' % (d.max(), d.mean(), (ref.argmax(-1) == new.argmax(-1))[m].float().mean()), flush=True)
