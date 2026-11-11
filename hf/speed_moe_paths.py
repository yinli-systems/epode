"""Decode speed of the MoE paths on real prompts (GSM8K test questions, varied routing): bmm (one host sync per layer)
vs dense (no sync). usage: speed_moe_paths.py <hf_dir_with_candidate_code> [batch ...]"""
import sys, time, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
p = sys.argv[1]; batches = [int(b) for b in sys.argv[2:]] or [64, 128]
tok = PreTrainedTokenizerFast.from_pretrained(p)
model = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
mod = sys.modules[type(model).__module__]
qs = [r['question'] for r in load_dataset('openai/gsm8k', 'main', split='test')]
for B in batches:
    seqs = [[0] + tok.encode('Question: ' + q + '\nAnswer:', add_special_tokens=False) for q in qs[200:200 + B]]
    T = max(map(len, seqs)); x = torch.zeros(B, T, dtype=torch.long); a = torch.zeros_like(x)
    for i, s in enumerate(seqs):
        x[i, T - len(s):] = torch.tensor(s); a[i, T - len(s):] = 1
    x, a = x.cuda(), a.cuda()
    outs = {}
    for name, dense in (('bmm', 0), ('dense', 256)):
        mod.MOE_DENSE_MAX = dense
        model.generate(x[:4], attention_mask=a[:4], max_new_tokens=8, do_sample=False, eos_token_id=0, pad_token_id=0)   # warm-up
        torch.cuda.synchronize(); t = time.time()
        o = model.generate(x, attention_mask=a, max_new_tokens=128, min_new_tokens=128, do_sample=False, eos_token_id=0, pad_token_id=0)
        torch.cuda.synchronize(); dt = time.time() - t; outs[name] = o[:, T:]
        print('SPEED %-5s batch %3d: %.1f s for 128 tokens, %.0f tok/s, %.0f ms/step, peak %.1f GiB' % (name, B, dt, B * 128 / dt, 1000 * dt / 128, torch.cuda.max_memory_allocated() / 2**30), flush=True)
    same = (outs['bmm'] == outs['dense']).all(-1).float().mean().item()
    print('SAME greedy 128 tokens identical for %.0f%% of %d prompts' % (100 * same, B), flush=True)
