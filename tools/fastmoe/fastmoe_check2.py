#!/usr/bin/env python3
"""Positive control for the fast paths of hf/modeling_epode.py (dense decode MoE, grouped-GEMM experts, GQA fold, CUDA-graph
generate) against the reference path (per-expert loop, enable_gqa, transformers generate) of the same file, on one
checkpoint and real text: logits (max / mean abs diff, next-token argmax agreement, per-sequence log-likelihood),
greedy generation (identical continuations) and wall time of both paths for scoring and for generation.
usage: fastmoe_check.py <dir with the patched modeling_epode.py> <ckpt.f16.pt> [mem-frac]"""
import glob, json, sys, time
import torch
sys.path.insert(0, sys.argv[1]); import modeling_epode as ME          # the patched module, before lm_eval17 imports it
R = '/opt/keyframe-v12-20261106'; sys.path.insert(1, R)
torch.cuda.set_per_process_memory_fraction(float(sys.argv[3]) if len(sys.argv) > 3 else 0.08)
import lm_eval17
from transformers import PreTrainedTokenizerFast
tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
t0 = time.time(); model = lm_eval17.build_direct(sys.argv[2], R + '/kf7b65_cfg.json'); print('loaded', round(time.time() - t0), 's', flush=True)

text = '\n'.join(open(f).read() for f in sorted(glob.glob(R + '/reports/*.md'))[:40])
ids = tok(text, add_special_tokens=False)['input_ids']
L = 512; seqs = torch.tensor([[0] + ids[i * L:(i + 1) * L - 1] for i in range(6)], device='cuda')

def mode(opt):
    ME.MOE_DENSE_MAX = 256 if opt else 0; ME.MOE_BMM_MAX = 16384 if opt else 0; ME.MOE_GROUPED = opt; ME.GQA_FOLD = opt; ME.FAST_GEN = opt

def run(grouped, fn):
    mode(grouped); torch.cuda.synchronize(); t = time.time()
    with torch.no_grad(): r = fn()
    torch.cuda.synchronize(); return r, time.time() - t

score = lambda: model(seqs).logits.float()
run(True, score); run(False, score)                                          # warm-up of both paths
la, ta = run(False, score); lb, tb = run(True, score)
d = (la - lb).abs()
lp = lambda lg: torch.log_softmax(lg[:, :-1], -1).gather(-1, seqs[:, 1:, None]).squeeze(-1).sum(-1)
ll_a, ll_b = lp(la), lp(lb)
print(json.dumps(dict(logits_max_abs=round(d.max().item(), 4), logits_mean_abs=round(d.mean().item(), 5),
                      argmax_agree=round((la.argmax(-1) == lb.argmax(-1)).float().mean().item(), 5),
                      loglik_max_rel=round(((ll_a - ll_b).abs() / ll_a.abs()).max().item(), 6),
                      score_s_loop=round(ta, 3), score_s_grouped=round(tb, 3))), flush=True)
# noise floor: the same loop path on the same text, scored in two half batches (other kernel shapes, same math)
lc, _ = run(False, lambda: torch.cat([model(seqs[:3]).logits.float(), model(seqs[3:]).logits.float()]))
dn = (la - lc).abs()
print(json.dumps(dict(noise_loop_vs_loop_max_abs=round(dn.max().item(), 4), noise_mean_abs=round(dn.mean().item(), 5),
                      noise_argmax_agree=round((la.argmax(-1) == lc.argmax(-1)).float().mean().item(), 5),
                      noise_loglik_max_rel=round(((ll_a - lp(lc)).abs() / ll_a.abs()).max().item(), 6))), flush=True)
del la, lb, lc, d, dn

prompts = [tok.decode(ids[i * 300:(i * 300) + 200]) for i in range(32)]
tok.padding_side = 'left'
enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False, return_token_type_ids=False).to('cuda')
gen = lambda: model.generate(**enc, max_new_tokens=128, do_sample=False, pad_token_id=0, eos_token_id=None)
run(True, gen)
ga, tga = run(False, gen); gb, tgb = run(True, gen)
same = (ga == gb).all(-1).float().mean().item()
first_diff = [((ga[i] != gb[i]).nonzero()[:1].tolist() or [[None]])[0][0] for i in range(ga.size(0))]
print(json.dumps(dict(gen_identical=round(same, 3), first_diff_pos=first_diff, gen_s_loop=round(tga, 2), gen_s_grouped=round(tgb, 2),
                      speedup_gen=round(tga / tgb, 2), batch=32, new_tokens=128)), flush=True)
print('FASTMOE_CHECK_DONE', flush=True)
