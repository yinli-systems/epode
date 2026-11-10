#!/usr/bin/env python3
"""EleutherAI lm-eval on an Epode training checkpoint, through the HF port (hf17/modeling_epode.py).

The checkpoint is loaded with the training-side loader (eval_kf12.load), copied into EpodeForCausalLM (bf16 matmuls,
fp32 norms/router as in our own eval) and handed to lm-eval's HFLM together with a fast tokenizer built from the
training tokenizer file. Every document in training starts after <|eot|> (id 0), so that token is the BOS lm-eval
prepends. Competitor models run through the same tasks with lm-eval's stock `hf` model, so all numbers share one harness.

usage: lm_eval17.py --ckpt X.pt --cfg kf14_A_cfg.json --tok tok/bpe49152.json --tasks piqa,hellaswag --out out.json
                    [--fewshot K] [--limit N] [--batch 32]
"""
import argparse, json, sys, time
import torch
sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17')
import eval_kf12 as E, keyframe_extreme_backend as backend
from modeling_epode import EpodeConfig, EpodeForCausalLM


def build(ck, cfgp):
    backend.configure_performance(True); backend.enable_fa4()
    ref, c = E.load(ck, cfgp); cfg = json.load(open(cfgp))
    hf = EpodeForCausalLM(EpodeConfig(vocab_size=cfg['vocab'], moe_top_k=cfg['top_k'],
                                      **{k: v for k, v in cfg.items() if k not in ('vocab', 'aux_alpha', 'top_k')}))
    sd = {k.replace('emb.base.', 'emb.'): v for k, v in ref.state_dict().items()
          if not k.endswith('.load') and k != 'head.weight' and not k.startswith('mtp_')}      # MTP heads are training-only
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    missing = [m for m in missing if m != 'head.weight']
    if missing or unexpected:
        raise SystemExit(f'checkpoint does not match the HF port: missing {missing[:4]} unexpected {unexpected[:4]}')
    del ref, sd; torch.cuda.empty_cache()
    hf = hf.to(torch.bfloat16).cuda().eval()
    for n, p in hf.named_parameters():                     # norms, router and value-residual lambdas stay fp32 as in eval
        if p.dim() < 2 or n.endswith('router'):
            p.data = p.data.float()
    return hf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--cfg', required=True); ap.add_argument('--tok', required=True)
    ap.add_argument('--tasks', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--fewshot', type=int, default=None); ap.add_argument('--limit', type=float, default=None)
    ap.add_argument('--batch', type=int, default=32); ap.add_argument('--max-length', type=int, default=4096)
    a = ap.parse_args()
    from transformers import PreTrainedTokenizerFast
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    tok = PreTrainedTokenizerFast(tokenizer_file=a.tok, bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
    model = build(a.ckpt, a.cfg)
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=a.batch, max_length=a.max_length, add_bos_token=True)
    t0 = time.time()
    res = lm_eval.simple_evaluate(model=lm, tasks=a.tasks.split(','), num_fewshot=a.fewshot, limit=a.limit,
                                  batch_size=a.batch, bootstrap_iters=0, log_samples=False)
    out = dict(ckpt=a.ckpt, cfg=a.cfg, tok=a.tok, fewshot=a.fewshot, limit=a.limit, seconds=round(time.time() - t0),
               results=res['results'], n_samples=res.get('n-samples'), versions=res.get('versions'))
    json.dump(out, open(a.out, 'w'), indent=1, default=str)
    for t, r in res['results'].items():
        keep = {k: round(v * 100, 2) for k, v in r.items() if isinstance(v, float) and 'stderr' not in k}
        print('LMEVAL', t, json.dumps(keep), flush=True)
    print('LMEVAL_DONE', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
