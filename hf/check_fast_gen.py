"""CUDA-graph greedy generation (FAST_GEN) vs transformers' generate on the same model: identical outputs (up to bf16
kernel noise), with and without lm-eval's stop-sequence criteria, and the speed of both.
usage: check_fast_gen.py <hf_dir_with_candidate_code> [batch] [new_tokens]"""
import sys, time, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
from lm_eval.models.utils_hf import stop_sequences_criteria
p = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 32; N = int(sys.argv[3]) if len(sys.argv) > 3 else 128
tok = PreTrainedTokenizerFast.from_pretrained(p)
model = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
mod = sys.modules[type(model).__module__]
qs = [r['question'] for r in load_dataset('openai/gsm8k', 'main', split='test')][500:500 + B]
seqs = [[0] + tok.encode('Question: ' + q + '\nAnswer:', add_special_tokens=False) for q in qs]
T = max(map(len, seqs)); x = torch.zeros(B, T, dtype=torch.long); a = torch.zeros_like(x)
for i, s in enumerate(seqs):
    x[i, T - len(s):] = torch.tensor(s); a[i, T - len(s):] = 1
x, a = x.cuda(), a.cuda()
res = {}
for stop in (False, True):
    for name, fast in (('hf', False), ('fast', True)):
        mod.FAST_GEN = fast
        sc = stop_sequences_criteria(tok, ['\n\n', 'Question:', '<|eot|>'], T, B) if stop else None
        torch.cuda.synchronize(); t = time.time()
        o = model.generate(input_ids=x, attention_mask=a, max_length=T + N, stopping_criteria=sc, do_sample=False,
                           pad_token_id=0, eos_token_id=0, use_cache=True)
        torch.cuda.synchronize(); dt = time.time() - t
        res[(stop, name)] = o[:, T:].cpu()
        print('GEN %-4s stop=%s batch %d: %.1f s, %d new tokens, %.0f tok/s' % (name, stop, B, dt, o.shape[1] - T, B * (o.shape[1] - T) / dt), flush=True)
    h, f = res[(stop, 'hf')], res[(stop, 'fast')]
    n = min(h.shape[1], f.shape[1])
    texts_same = sum(tok.decode(h[i]).split('\n\n')[0] == tok.decode(f[i]).split('\n\n')[0] for i in range(B))
    print('SAME stop=%s: shapes %s vs %s, identical token rows (first %d) %d of %d, identical first answers %d of %d' % (
        stop, tuple(h.shape), tuple(f.shape), n, int((h[:, :n] == f[:, :n]).all(-1).sum()), B, texts_same, B), flush=True)
