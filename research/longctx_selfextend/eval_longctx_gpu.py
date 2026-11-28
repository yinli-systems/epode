#!/usr/bin/env python3
"""GPU check of the Self-Extend mode on real Saga weights (training checkpoint .pt, loaded like hf_port.build).

1. lossless on real weights: for real texts of 1k-4k tokens, logits with self-extend on == off (torch.equal), and greedy
   generations that stay <= 4096 tokens are token-identical;
2. needle-in-a-haystack at 4k / 8k / 16k / 32k (en + zh, 5 depths; prompts and haystack as /opt/saga_loop/code/niah_hf.py:
   SQuAD contexts / Chinese chat eval sets), self-extend off (plain RoPE extrapolation) vs on. Chat checkpoints get the
   chat template, base checkpoints a completion prompt. Replies are decoded with the tokenizer (niah_hf.py compared the
   key against a string of token ids).
usage: eval_longctx_gpu.py CKPT.pt OUT.json --kind chat|base [--lengths 4096,8192,16384,32768] [--depths 5]
"""
import argparse, importlib.util, json, os, random, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, '/opt/keyframe-v12-20261106/runs17/chat')
import chat_format as CF
from tokenizers import Tokenizer


def load_modeling():
    for name, f in (('configuration_epode', 'configuration_epode.py'), ('modeling_epode_se', 'modeling_epode.py')):
        spec = importlib.util.spec_from_file_location(name, f'{HERE}/{f}'); m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m; spec.loader.exec_module(m)
    return sys.modules['configuration_epode'], sys.modules['modeling_epode_se']


def build(ckpt, cfg_json):
    C, M = load_modeling()
    conf = C.EpodeConfig(**{k: v for k, v in json.load(open(cfg_json)).items() if k not in ('architectures', 'auto_map', 'model_type', 'torch_dtype')})
    conf.max_position_embeddings = 65536
    ck = torch.load(ckpt, map_location='cpu', mmap=True, weights_only=False)
    sd = {k.replace('emb.base.', 'emb.'): v for k, v in ck['model'].items() if not k.endswith('.load') and not k.startswith('mtp_')}
    sd.pop('head.weight', None)
    old = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device('cuda'):
            hf = M.EpodeForCausalLM(conf)
    finally:
        torch.set_default_dtype(old)
    for n, p in hf.named_parameters():
        if p.dim() < 2 or n.endswith('router'):
            p.data = p.data.float()
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    missing = [m for m in missing if m != 'head.weight']
    if missing or unexpected:
        raise SystemExit(f'checkpoint does not match: missing {missing[:4]} unexpected {unexpected[:4]}')
    for n, b in hf.named_buffers():
        if n.endswith('ffn.bias') and n in sd:
            b.data = sd[n].float().cuda()
    return hf.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('out'); ap.add_argument('--kind', required=True, choices=('chat', 'base'))
    ap.add_argument('--lengths', default='4096,8192,16384,32768'); ap.add_argument('--depths', type=int, default=5)
    ap.add_argument('--cfg', default=f'{HERE}/ref_saga_config.json'); ap.add_argument('--tok', default='/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tok); E = lambda s: tok.encode(s, add_special_tokens=False).ids
    model = build(a.ckpt, a.cfg)
    from datasets import load_dataset
    sq = load_dataset('rajpurkar/squad', split='validation'); ctxs = list(dict.fromkeys(sq['context']))
    zh = [l.strip() for f in ['empathy_zh', 'zh_chat'] for l in open(f'/opt/chat17/evalsets/{f}.jsonl')]
    rnd = random.Random(7)
    eos = [CF.EOT_ID['saga7b'], CF.END_ID['saga7b']]
    report = dict(ckpt=a.ckpt, kind=a.kind)

    def se(on):
        os.environ['EPODE_SELF_EXTEND'] = '1' if on else '0'

    # ---- 1. lossless on real weights
    ok_logits, ok_gen, n_l = True, True, 0
    for L in (1024, 2048, 3500, 4096):
        text = ' '.join(rnd.sample(ctxs, 60)); ids = E(text)[:L]
        x = torch.tensor([ids], device='cuda')
        with torch.no_grad():
            se(False); a_ = model(input_ids=x).logits; se(True); b_ = model(input_ids=x).logits
        ok_logits &= torch.equal(a_, b_); n_l += 1
        if L <= 3500:
            with torch.no_grad():
                se(False); g0 = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=64, do_sample=False, eos_token_id=eos)
                se(True); g1 = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=64, do_sample=False, eos_token_id=eos)
            ok_gen &= torch.equal(g0, g1)
        del a_, b_; torch.cuda.empty_cache()
    report['lossless'] = dict(logits_bit_identical=bool(ok_logits), generations_identical=bool(ok_gen), lengths=[1024, 2048, 3500, 4096])
    print('LOSSLESS', report['lossless'], flush=True)

    # ---- 2. NIAH
    def hay(pool, target):
        out, n = [], 0
        while n < target - 160:
            p = rnd.choice(pool); out.append(p); n += len(E(p)) + 2
        return out
    rows, summ = [], {}
    depths = [round((i + 0.5) / a.depths, 2) for i in range(a.depths)]
    for L in map(int, a.lengths.split(',')):
        for lang in ('en', 'zh'):
            for d in depths:
                key = f"{rnd.choice(['AZURE', 'TITAN', 'NOVA', 'EMBER', 'ONYX'])}-{rnd.randint(1000, 9999)}-{rnd.choice(['KILO', 'DELTA', 'APEX', 'ORBIT'])}"
                if lang == 'en':
                    needle = f"Important record: the vault passkey for Project Lumen is {key}. Remember it."; parts = hay(ctxs, L)
                    q = "\n\nWhat is the vault passkey for Project Lumen? Reply with the passkey only."; cont = "\n\nThe vault passkey for Project Lumen is"
                else:
                    needle = f"重要记录：流明计划的金库口令是 {key}。请记住它。"; parts = hay(zh, L)
                    q = "\n\n流明计划的金库口令是什么？只回答口令。"; cont = "\n\n流明计划的金库口令是"
                parts.insert(int(len(parts) * d), needle)
                body = "\n\n".join(parts)
                if a.kind == 'chat':
                    ids = CF.prompt_ids('saga7b', [{'role': 'user', 'content': body + q}], E)
                else:
                    ids = [CF.EOT_ID['saga7b']] + E(body + cont)
                x = torch.tensor([ids], device='cuda')
                for on in (False, True):
                    se(on); t0 = time.time()
                    with torch.no_grad():
                        o = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=24, do_sample=False, eos_token_id=eos)
                    reply = tok.decode(o[0, len(ids):].tolist(), skip_special_tokens=True)
                    hit = key in reply; k = f'{"se" if on else "plain"}_{lang}_{L // 1024}k'
                    s_ = summ.setdefault(k, [0, 0]); s_[0] += hit; s_[1] += 1
                    rows.append(dict(L=L, ntok=len(ids), lang=lang, depth=d, self_extend=on, hit=hit, reply=reply[:80], seconds=round(time.time() - t0, 1)))
                    print(L, len(ids), lang, d, 'SE' if on else 'plain', hit, repr(reply[:60]), flush=True)
                    torch.cuda.empty_cache()
    report['niah'] = {k: round(100 * h / n, 1) for k, (h, n) in sorted(summ.items())}
    report['rows'] = rows
    json.dump(report, open(a.out, 'w'), ensure_ascii=False, indent=1)
    print('LONGCTX', json.dumps(report['lossless']), json.dumps(report['niah']), flush=True)


if __name__ == '__main__':
    main()
