"""Where a decode step's time goes (dense MoE path): torch.profiler over 16 cached decode steps at batch B on real
prompts; prints wall time per step, GPU kernel time per step, kernel launches per step and the top kernels."""
import sys, time, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
from torch.profiler import profile, ProfilerActivity
p, B = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64
tok = PreTrainedTokenizerFast.from_pretrained(p)
model = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
qs = [r['question'] for r in load_dataset('openai/gsm8k', 'main', split='test')][300:300 + B]
seqs = [[0] + tok.encode('Question: ' + q + '\nAnswer:', add_special_tokens=False) for q in qs]
T = max(map(len, seqs)); x = torch.zeros(B, T, dtype=torch.long); a = torch.zeros_like(x)
for i, s in enumerate(seqs):
    x[i, T - len(s):] = torch.tensor(s); a[i, T - len(s):] = 1
x, a = x.cuda(), a.cuda()
with torch.no_grad():
    o = model(input_ids=x, attention_mask=a, use_cache=True); pkv = o.past_key_values; nxt = o.logits[:, -1:].argmax(-1)
    def step():
        global a, pkv, nxt
        a = torch.cat([a, torch.ones_like(nxt)], 1)
        o = model(input_ids=nxt, attention_mask=a, past_key_values=pkv, use_cache=True, logits_to_keep=1)
        pkv = o.past_key_values; nxt = o.logits[:, -1:].argmax(-1)
    for _ in range(4):
        step()
    torch.cuda.synchronize(); t = time.time()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(16):
            step()
        torch.cuda.synchronize()
    wall = (time.time() - t) / 16
ev = [e for e in prof.key_averages() if e.device_type.name == 'CUDA' or getattr(e, 'self_device_time_total', 0) > 0]
gpu = sum(getattr(e, 'self_device_time_total', getattr(e, 'self_cuda_time_total', 0)) for e in prof.key_averages()) / 16 / 1000
launches = sum(e.count for e in prof.key_averages() if e.key in ('cudaLaunchKernel', 'cuLaunchKernel', 'cudaLaunchKernelExC')) / 16
print('PROFILE batch %d: wall %.1f ms/step, GPU kernels %.1f ms/step (%.0f%%), %.0f kernel launches/step' % (B, 1000 * wall, gpu, 100 * gpu / (1000 * wall), launches), flush=True)
print(prof.key_averages().table(sort_by='self_device_time_total' if hasattr(prof.key_averages()[0], 'self_device_time_total') else 'self_cuda_time_total', row_limit=12)[:3500], flush=True)
