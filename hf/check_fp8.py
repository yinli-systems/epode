#!/usr/bin/env python3
"""FP8 weights (EPODE_FP8 path of hf/modeling_epode.py) against bf16, same checkpoint, same fused kernels, real text:
  K  kernel control: _lin with the FP8 copy vs F.linear with the dequantized weight (must agree to accumulation order),
     and the weight quantization error itself (vs the bf16 weight)
  N  scoring: next-token NLL (perplexity), argmax agreement and mean |dlogit|, FP8 vs bf16, on GSM8K train text and on
     our own Python sources; noise floor = bf16 vs bf16 with other call shapes (4-row vs 8-row calls)
  T  teacher-forced decoding (batch 16, left padding): FP8 decode step vs bf16 decode step vs the bf16 full forward
usage: check_fp8.py <port dir> <ckpt.f16.pt> [mem-frac]"""
import glob, json, math, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, sys.argv[1]); import modeling_epode as ME
R = '/opt/keyframe-v12-20261106'; sys.path.insert(1, R)
torch.cuda.set_per_process_memory_fraction(float(sys.argv[3]) if len(sys.argv) > 3 else 0.4)
torch.backends.cuda.enable_cudnn_sdp(False)
import lm_eval17
from transformers import PreTrainedTokenizerFast
tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
model = lm_eval17.build_direct(sys.argv[2], R + '/kf7b65_cfg.json').eval(); c = model.config
from datasets import load_dataset
gsm = '\n\n'.join(r['question'] + '\n' + r['answer'] for r in load_dataset('openai/gsm8k', 'main', split='train'))
code = '\n\n'.join(open(f).read() for f in sorted(glob.glob(R + '/*.py')))
ME.FP8 = True; t0 = time.time(); model._fp8_prepare(); print('fp8 prepared in %.1f s' % (time.time() - t0), flush=True)
dev = 'cuda'

def show(tag, **kw): print('FP8CHECK', tag, json.dumps(kw), flush=True)

with torch.no_grad():
    # K: kernel control on layer 5's q/g/k/v projection and expert 0's w13
    a = model.blocks[5].attn
    x = torch.randn(37, c.d, device=dev).to(torch.bfloat16)
    q, sc = a._qkv8; deq = (q.float() * sc[:, None]).to(torch.bfloat16)
    y8 = ME._lin(x, a._wqkv, a._qkv8); yd = F.linear(x, deq); yb = F.linear(x, a._wqkv)
    rel = lambda u, v: round(((u.float() - v.float()).norm() / v.float().norm()).item(), 6)
    wq_err = ((deq.float() - a._wqkv.float()).norm() / a._wqkv.float().norm()).item()
    e = model.blocks[5].ffn; deq13 = (e._w13_q[0].float() * e._w13_s[0][:, None])
    show('K_kernels', lin8_vs_dequant_linear=rel(y8, yd), lin8_vs_bf16_weight=rel(y8, yb), qkv_weight_rel_err=round(wq_err, 6),
         expert0_w13_weight_rel_err=round(((deq13 - e.w13[0].float()).norm() / e.w13[0].float().norm()).item(), 6))
    # N: scoring with the fused prefill; statistics per 8-row chunk (no full logit tensors kept)
    for name, text in (('gsm8k_train', gsm), ('python_sources', code)):
        ids = tok(text, add_special_tokens=False)['input_ids']; L, rows = 1024, 32
        X = torch.tensor([[0] + ids[i * (L - 1):(i + 1) * (L - 1)] for i in range(rows)], device=dev)
        acc = dict(n=0, nll_bf16=0.0, nll_bf16_4=0.0, nll_fp8=0.0, agree_fp8=0, agree_noise=0, mad_fp8=0.0, mad_noise=0.0)
        for r0 in range(0, rows, 8):
            xb = X[r0:r0 + 8]; tgt = xb[:, 1:].reshape(-1)
            ME.FP8 = False
            lb = model(xb).logits[:, :-1].float().reshape(-1, c.vocab_size)
            l4 = torch.cat([model(xb[:4]).logits[:, :-1].float(), model(xb[4:]).logits[:, :-1].float()]).reshape(-1, c.vocab_size)
            ME.FP8 = True
            l8 = model(xb).logits[:, :-1].float().reshape(-1, c.vocab_size)
            acc['n'] += tgt.numel()
            acc['nll_bf16'] += F.cross_entropy(lb, tgt, reduction='sum').item()
            acc['nll_bf16_4'] += F.cross_entropy(l4, tgt, reduction='sum').item()
            acc['nll_fp8'] += F.cross_entropy(l8, tgt, reduction='sum').item()
            am = lb.argmax(-1)
            acc['agree_fp8'] += int((l8.argmax(-1) == am).sum()); acc['agree_noise'] += int((l4.argmax(-1) == am).sum())
            acc['mad_fp8'] += (l8 - lb).abs().mean(-1).sum().item(); acc['mad_noise'] += (l4 - lb).abs().mean(-1).sum().item()
            del lb, l4, l8
        n = acc['n']; nb, n4, n8 = acc['nll_bf16'] / n, acc['nll_bf16_4'] / n, acc['nll_fp8'] / n
        show('N_' + name, tokens=n, nll_bf16=round(nb, 5), nll_fp8=round(n8, 5), ppl_change_pct=round(100 * (math.exp(n8 - nb) - 1), 3),
             nll_noise_bf16_4row=round(n4 - nb, 5), argmax_fp8_vs_bf16=round(acc['agree_fp8'] / n, 5),
             argmax_noise_bf16=round(acc['agree_noise'] / n, 5), mean_abs_dlogit_fp8=round(acc['mad_fp8'] / n, 5),
             mean_abs_dlogit_noise=round(acc['mad_noise'] / n, 5))
    # T: teacher-forced decoding
    ids = tok(gsm, add_special_tokens=False)['input_ids']
    B, T0, steps = 16, 64, 192; Lr = T0 + steps + 1
    X = torch.tensor([[0] + ids[300000 + i * Lr:300000 + (i + 1) * Lr - 1] for i in range(B)], device=dev); am = torch.ones_like(X)
    for i in range(B): X[i, :3 * i] = 0; am[i, :3 * i] = 0
    ME.FP8 = False; full = torch.cat([model(X[i:i + 4], attention_mask=am[i:i + 4]).logits.float() for i in range(0, B, 4)])[:, T0:T0 + steps]
    outs = {}
    for tag, fp8 in (('bf16', False), ('fp8', True)):
        ME.FP8 = fp8
        o = model(input_ids=X[:, :T0], attention_mask=am[:, :T0], use_cache=True, logits_to_keep=1)
        st = model._static_state(X[:, :T0], am[:, :T0], steps + 1, o.past_key_values, X[:, T0]); del o
        st['logits'] = torch.empty(B, c.vocab_size, device=dev); model._fused_prepare(); r = []
        for j in range(steps):
            st['tok'][:, 0] = X[:, T0 + j]; model._fused_step(st); r.append(st['logits'].clone())
        outs[tag] = torch.stack(r, 1)
    ag = lambda u, v: round((u.argmax(-1) == v.argmax(-1)).float().mean().item(), 5)
    nll = lambda lg: F.cross_entropy(lg.reshape(-1, lg.size(-1)), X[:, T0 + 1:T0 + steps + 1].reshape(-1)).item()
    show('T_decode_B16', fp8_vs_bf16_step=ag(outs['fp8'], outs['bf16']), bf16_step_vs_full=ag(outs['bf16'], full),
         fp8_step_vs_full=ag(outs['fp8'], full), nll_full=round(nll(full), 5), nll_bf16_step=round(nll(outs['bf16']), 5),
         nll_fp8_step=round(nll(outs['fp8']), 5))
print('FP8CHECK_DONE', flush=True)
