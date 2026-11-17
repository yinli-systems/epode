"""vLLM plugin (tools/vllm_epode) vs the HF port (hf_port.build) for Verse 1B / Canto 3.3B, as tools/vllm_epode/parity_vllm.py:
prompts (venv, CPU): 32 GSM8K questions + 4 ~3,000-token prompts (past the 1,024 window), EOT first
vllm (vLLM venv, GPU): greedy 64 (long: 32) new tokens ignoring EOS, top-1 and log-prob of every prompt token
ref (venv, GPU): HF full forward + greedy generate; compares argmax agreement, |dlogprob|, generated tokens. Control: ref vs ref.
usage: parity_vllm_small.py prompts|vllm|ref KIND WORK [EXPORT_DIR | CKPT]"""
import json, os, sys
step, kind, W = sys.argv[1:4]; os.makedirs(W, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if step == 'prompts':
    import chat_format
    from datasets import load_dataset
    enc = chat_format.encoder(kind); eot = chat_format.EOT_ID[kind]
    qs = ['Question: ' + r['question'] + '\nAnswer:' for r in load_dataset('openai/gsm8k', 'main', split='test')][:32]
    ds = load_dataset('openai/gsm8k', 'main', split='train')
    P = [[eot] + enc(q) for q in qs]; N = [64] * len(P)
    for k in range(4):
        t = '\n\n'.join(r['question'] + '\n' + r['answer'] for r in ds.select(range(40 * k, 40 * k + 40)))
        P.append([eot] + enc(t)[:3000] + enc('\n\n' + qs[k])); N.append(32)
    json.dump({'prompts': P, 'new': N}, open(f'{W}/prompts.json', 'w')); print('PROMPTS', len(P), flush=True)
elif step == 'vllm':
    from vllm import LLM, SamplingParams
    d = json.load(open(f'{W}/prompts.json'))
    llm = LLM(model=sys.argv[4], dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.25, enable_prefix_caching=False,
              seed=0, max_num_seqs=64, attention_backend='TRITON_ATTN')
    sp = [SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, prompt_logprobs=1) for n in d['new']]
    outs = llm.generate([{'prompt_token_ids': p} for p in d['prompts']], sp)
    res = []
    for p, o in zip(d['prompts'], outs):
        top1, lp = [], []
        for j, e in enumerate(o.prompt_logprobs[1:], 1):
            top1.append(next(t for t, v in e.items() if v.rank == 1)); lp.append(e[p[j]].logprob)
        res.append({'gen': list(o.outputs[0].token_ids), 'top1': top1, 'lp': lp})
    json.dump(res, open(f'{W}/vllm_out.json', 'w')); print('VLLM_DONE', len(res), res[0]['gen'][:10], flush=True)
elif step == 'ref':
    import torch, hf_port
    torch.backends.cuda.enable_cudnn_sdp(False)
    d = json.load(open(f'{W}/prompts.json')); model = hf_port.build(kind, sys.argv[4]); eot = hf_port.KINDS[kind]['eot']
    ref = []
    with torch.no_grad():
        for p, n in zip(d['prompts'], d['new']):
            ids = torch.tensor([p], device='cuda'); lg = model(input_ids=ids).logits[0].float().log_softmax(-1)
            top1 = lg[:-1].argmax(-1).tolist(); lp = lg[:-1].gather(-1, ids[0, 1:, None])[:, 0].tolist()
            o = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False, pad_token_id=eot, eos_token_id=None)
            ref.append({'gen': o[0, ids.size(1):].tolist(), 'top1': top1, 'lp': lp})
    def compare(a, b, tag):
        tot = sum(len(r['top1']) for r in a)
        agree = sum(x == y for ra, rb in zip(a, b) for x, y in zip(ra['top1'], rb['top1'])) / tot
        dlp = [abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra['lp'], rb['lp'])]
        nll = lambda z: -sum(x for r in z for x in r['lp']) / tot
        first = [next((j for j, (x, y) in enumerate(zip(ra['gen'], rb['gen'])) if x != y), None) for ra, rb in zip(a, b)]
        lng = sum(x == y for ra, rb in zip(a[32:], b[32:]) for x, y in zip(ra['top1'][1024:], rb['top1'][1024:])) / max(1, sum(len(r['top1'][1024:]) for r in a[32:]))
        r = dict(tag=tag, kind=kind, argmax_agree=agree, argmax_agree_past_1024=lng, mean_abs_dlogprob=sum(dlp) / len(dlp),
                 nll_hf=nll(a), nll_other=nll(b), gen_identical=sum(f is None for f in first), gen_n=len(a), first_divergence=first)
        print('PARITY_' + tag, json.dumps(r), flush=True); return r
    c = compare(ref, ref, 'CONTROL'); assert c['argmax_agree'] == 1 and c['gen_identical'] == c['gen_n']
    v = compare(ref, json.load(open(f'{W}/vllm_out.json')), 'VLLM_VS_HF')
    ok = v['argmax_agree'] > 0.985 and abs(v['nll_hf'] - v['nll_other']) / v['nll_hf'] < 0.005
    json.dump(dict(control=c, vllm=v, ok=ok), open(f'{W}/parity.json', 'w'), indent=1); print('VLLM_PARITY', 'OK' if ok else 'FAIL', kind, flush=True)
