#!/usr/bin/env python3
"""Positive control for the Triton paths of hf/modeling_epode.py (EPODE_MOE_FUSED small-batch experts, EPODE_FUSED_STEP
decoder) against the current torch paths of the same file, on one checkpoint and real text (GSM8K train
questions with worked answers). Every comparison prints next-token argmax agreement and max / mean |logit difference|.
  A  one MoE layer on its real input: chosen experts and weights (Triton router vs torch), layer output fused vs dense
     vs per-expert loop
  B  scoring forward, 8 x 32 tokens per call (decode-sized, <= 256 tokens): fused experts vs dense experts (current);
     noise floor: dense vs the same text in 4-row calls, dense vs grouped GEMM, dense vs loop
  C  teacher-forced decoding over static KV buffers (the real next token fed back each step), left-padded rows, and long
     rows past the 1024 window: fused step vs the current torch step vs the full forward of the same text
  D  greedy generate(), 32 left-padded prompts x 128 tokens: fused CUDA graph vs current CUDA graph, and wall time
  E  scoring forward 16 x 512 (grouped experts) with EPODE_FUSED_PREFILL (fused q/k norm + RoPE + value residual), with
     SDPA + fused gate, with the band-limited flash kernel, and with Triton grouped experts, vs current; unpadded / left- /
     right-padded rows;
     noise floor: current in 4-row vs 8-row calls
Control: identical inputs through one path must agree exactly (printed as control_same_path).
usage: check_fused.py <port dir> <ckpt.f16.pt> [mem-frac]"""
import glob, json, sys, time
import torch
sys.path.insert(0, sys.argv[1]); import modeling_epode as ME          # the candidate port, before lm_eval17 imports one
R = '/opt/keyframe-v12-20261106'; sys.path.insert(1, R)
torch.cuda.set_per_process_memory_fraction(float(sys.argv[3]) if len(sys.argv) > 3 else 0.3)
torch.backends.cuda.enable_cudnn_sdp(False)
import lm_eval17
from transformers import PreTrainedTokenizerFast
tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
t0 = time.time(); model = lm_eval17.build_direct(sys.argv[2], R + '/kf7b65_cfg.json').eval(); print('loaded', round(time.time() - t0), 's', flush=True)
c = model.config
try:                                            # real text: GSM8K train questions + worked answers (cached), else our .py files
    from datasets import load_dataset
    text = '\n\n'.join(r['question'] + '\n' + r['answer'] for r in load_dataset('openai/gsm8k', 'main', split='train'))
except Exception as e:
    print('gsm8k train not available:', repr(e)[:200], flush=True)
    text = '\n'.join(open(f).read() for f in sorted(glob.glob(R + '/*.py')))
ids = tok(text, add_special_tokens=False)['input_ids']
assert len(ids) > 200000, len(ids)
print('text tokens', len(ids), flush=True)
dev = 'cuda'


def mode(fused=False, dense_max=256, grouped=True, bmm=16384, step=False, prefill=False, attn=True, tg=True):
    ME.MOE_FUSED, ME.MOE_DENSE_MAX, ME.MOE_GROUPED, ME.MOE_BMM_MAX, ME.FUSED_STEP = fused, dense_max, grouped, bmm, step
    ME.FUSED_PREFILL, ME.FUSED_ATTN, ME.MOE_TGROUPED = prefill, attn, tg


CUR = dict()                                    # the current defaults: dense experts <= 256 tokens, grouped GEMM above
FUSED = dict(fused=True, step=True, prefill=True)   # the whole new stack


class Acc:
    def __init__(s): s.n = s.agree = 0; s.mx = 0.0; s.sm = 0.0
    def add(s, a, b):
        a, b = a.float(), b.float(); d = (a - b).abs()
        s.n += a.size(0); s.agree += int((a.argmax(-1) == b.argmax(-1)).sum()); s.mx = max(s.mx, d.max().item()); s.sm += d.mean(-1).sum().item()
        return s
    def out(s): return dict(n=s.n, argmax_agree=round(s.agree / max(s.n, 1), 5), max_abs=round(s.mx, 4), mean_abs=round(s.sm / max(s.n, 1), 5))


def show(tag, **kw):
    print('CHECK', tag, json.dumps({k: (v.out() if isinstance(v, Acc) else v) for k, v in kw.items()}), flush=True)


with torch.no_grad():
    # ---- A: one MoE layer -------------------------------------------------------------------------------------------------
    blk = model.blocks[5]; got = {}
    hk = blk.ffn.register_forward_hook(lambda m, i, o: got.setdefault('x', i[0].detach().clone()))
    mode(**CUR); model(torch.tensor([[0] + ids[:255]], device=dev)); hk.remove()
    x = got['x'].reshape(-1, c.d).float()
    sc = torch.sigmoid(torch.nn.functional.linear(x, blk.ffn.router.float()))
    idx_t = torch.topk(sc + blk.ffn.bias.float(), c.moe_top_k, -1).indices
    w_t = sc.gather(-1, idx_t); w_t = w_t / w_t.sum(-1, keepdim=True)
    out, wt = ME._moe_routed(blk.ffn, x.contiguous(), x.to(torch.bfloat16))
    idx_f = torch.empty(x.size(0), c.moe_top_k, device=dev, dtype=torch.int32)        # chosen experts from the kernel
    ME._k_route[(x.size(0),)](torch.nn.functional.linear(x.contiguous(), blk.ffn.router), blk.ffn.bias, idx_f, torch.empty_like(wt),
                              E=c.n_exp, EP=ME._np2(c.n_exp + 1), K=c.moe_top_k)
    same_set = (idx_f.long().sort(-1).values == idx_t.sort(-1).values).all(-1).float().mean().item()
    wf = torch.zeros_like(sc).scatter_(1, idx_f.long(), wt); wtt = torch.zeros_like(sc).scatter_(1, idx_t, w_t)
    ys = {}
    for name, m in (('dense', CUR), ('fused', FUSED), ('loop', dict(dense_max=0, grouped=False, bmm=0)), ('grouped', dict(dense_max=0))):
        mode(**m); ys[name] = blk.ffn(got['x']).reshape(-1, c.d).float()
    rel = lambda a, b: round(((a - b).norm() / b.norm()).item(), 6)
    show('A_layer5', tokens=x.size(0), same_expert_set=round(same_set, 5), weight_max_abs=round((wf - wtt).abs().max().item(), 8),
         rel_fused_dense=rel(ys['fused'], ys['dense']), rel_loop_dense=rel(ys['loop'], ys['dense']),
         rel_grouped_dense=rel(ys['grouped'], ys['dense']), rel_fused_loop=rel(ys['fused'], ys['loop']))

    # ---- B: scoring forward, decode-sized calls ----------------------------------------------------------------------------
    L = 32; rows = [[0] + ids[i * (L - 1):(i + 1) * (L - 1)] for i in range(8 * 16)]
    X = torch.tensor(rows, device=dev)
    res = {}
    for name, m, step in (('cur', CUR, 8), ('cur4', CUR, 4), ('fused', FUSED, 8), ('grouped', dict(dense_max=0), 8),
                          ('loop', dict(dense_max=0, grouped=False, bmm=0), 8)):
        mode(**m); torch.cuda.synchronize(); t = time.time()
        res[name] = torch.cat([model(X[i:i + step]).logits.float() for i in range(0, X.size(0), step)]).reshape(-1, c.vocab_size)
        torch.cuda.synchronize(); res[name + '_s'] = round(time.time() - t, 2)
    mode(**CUR); again = torch.cat([model(X[i:i + 8]).logits.float() for i in range(0, X.size(0), 8)]).reshape(-1, c.vocab_size)
    show('B_forward_8x32', control_same_path=Acc().add(res['cur'], again), fused_vs_cur=Acc().add(res['fused'], res['cur']),
         noise_cur_vs_cur4rows=Acc().add(res['cur4'], res['cur']), noise_grouped_vs_cur=Acc().add(res['grouped'], res['cur']),
         noise_loop_vs_cur=Acc().add(res['loop'], res['cur']), fused_vs_loop=Acc().add(res['fused'], res['loop']),
         seconds={k: v for k, v in res.items() if k.endswith('_s')})
    del res, again

    # ---- C: teacher-forced decoding ----------------------------------------------------------------------------------------
    def teacher(B, T0, steps, pads, off):
        Lr = T0 + steps + 1
        off = max(0, min(off, len(ids) - B * Lr - 1)); assert len(ids) >= B * Lr + 1, 'not enough text'
        seqs = [[0] + ids[off + i * Lr:off + (i + 1) * Lr - 1] for i in range(B)]
        X = torch.tensor(seqs, device=dev)
        am = torch.ones_like(X)
        for i, p in enumerate(pads):                                 # left padding: row i's first p slots are pad
            X[i, :p] = 0; am[i, :p] = 0
        mode(**CUR)
        full = torch.cat([model(X[i:i + 4], attention_mask=am[i:i + 4]).logits.float() for i in range(0, B, 4)])   # scoring path
        accs = {k: Acc() for k in ('fused_vs_full', 'cur_vs_full', 'fused_vs_cur')}
        for name, m in (('cur', CUR), ('fused', FUSED)):
            mode(**m)
            o = model(input_ids=X[:, :T0], attention_mask=am[:, :T0], use_cache=True, logits_to_keep=1)
            st = model._static_state(X[:, :T0], am[:, :T0], steps + 1, o.past_key_values, X[:, T0])
            st['logits'] = torch.empty(B, c.vocab_size, device=dev)
            if name == 'fused':
                model._fused_prepare()
            outs = []
            for j in range(steps):
                st['tok'][:, 0] = X[:, T0 + j]
                if name == 'fused':
                    model._fused_step(st)
                else:
                    w = T0 + j; model._graph_step(st, min(st['k'][0].size(2), ((w + 1 + 255) // 256) * 256))
                outs.append(st['logits'].clone())
            res[name] = torch.stack(outs, 1)                         # (B, steps, V)
            del st, o
        ref = full[:, T0:T0 + steps]
        accs['fused_vs_full'].add(res['fused'].reshape(-1, c.vocab_size), ref.reshape(-1, c.vocab_size))
        accs['cur_vs_full'].add(res['cur'].reshape(-1, c.vocab_size), ref.reshape(-1, c.vocab_size))
        accs['fused_vs_cur'].add(res['fused'].reshape(-1, c.vocab_size), res['cur'].reshape(-1, c.vocab_size))
        show(f'C_teacher_B{B}_T0{T0}_steps{steps}_pads{max(pads)}', **accs)
        res.clear()

    res = {}
    teacher(16, 64, 192, [3 * i for i in range(16)], 0)              # batch 16, left padding up to 45 slots
    teacher(1, 200, 300, [0], 50000)                                 # batch 1 (more KV splits)
    teacher(4, 1000, 400, [0, 0, 7, 30], 80000)                      # rows past the 1024-slot local window

    # ---- D: greedy generation through generate() ---------------------------------------------------------------------------
    ME.FAST_GEN = True
    prompts = [tok.decode(ids[i * 300:(i * 300) + 40 + 5 * i]) for i in range(32)]
    tok.padding_side = 'left'
    enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False, return_token_type_ids=False).to(dev)
    gen = lambda: model.generate(**enc, max_new_tokens=128, do_sample=False, pad_token_id=0, eos_token_id=None)
    outs = {}
    for name, m in (('cur', CUR), ('fused', FUSED), ('cur', CUR), ('fused', FUSED)):  # second round timed after warm-up
        mode(**m); torch.cuda.synchronize(); t = time.time(); outs[name] = gen(); torch.cuda.synchronize(); outs[name + '_s'] = round(time.time() - t, 2)
    a, b = outs['cur'][:, enc['input_ids'].size(1):], outs['fused'][:, enc['input_ids'].size(1):]
    first_diff = [((a[i] != b[i]).nonzero()[:1].tolist() or [[None]])[0][0] for i in range(a.size(0))]
    show('D_generate_32x128', identical_rows=int((a == b).all(-1).sum()), rows=a.size(0), first_diff_pos=first_diff,
         tok_s_cur=round(a.numel() / outs['cur_s']), tok_s_fused=round(b.numel() / outs['fused_s']))

    # ---- E: fused prefill ---------------------------------------------------------------------------------------------------
    X = torch.tensor([[0] + ids[200000 + i * 511:200000 + (i + 1) * 511] for i in range(16)], device=dev)
    for tag, pads, side in (('nopad', [0] * 16, 'left'), ('leftpad', [37 * i for i in range(16)], 'left'), ('rightpad', [29 * i for i in range(16)], 'right')):
        Xp, am = X.clone(), torch.ones_like(X)
        for i, p in enumerate(pads):
            if p:
                if side == 'left': Xp[i, :p] = 0; am[i, :p] = 0
                else: Xp[i, -p:] = 0; am[i, -p:] = 0
        keep = am.bool()
        out = {}
        for name, m, step in (('cur', CUR, 8), ('cur4', CUR, 4), ('prep_sdpa', dict(prefill=True, attn=False, tg=False), 8),
                              ('prep_flash', dict(prefill=True, tg=False), 8), ('prep_flash_tg', dict(prefill=True), 8)):
            mode(**m)
            out[name] = torch.cat([model(Xp[i:i + step], attention_mask=am[i:i + step]).logits.float() for i in range(0, 16, step)])[keep]
        show(f'E_prefill_16x512_{tag}', prep_sdpa_vs_cur=Acc().add(out['prep_sdpa'], out['cur']),
             prep_flash_vs_cur=Acc().add(out['prep_flash'], out['cur']), prep_flash_tgrouped_vs_cur=Acc().add(out['prep_flash_tg'], out['cur']),
             noise_cur_vs_cur4rows=Acc().add(out['cur4'], out['cur']))
    del out
print('CHECK_FUSED_DONE', flush=True)
