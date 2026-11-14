#!/usr/bin/env python3
"""Parity of the vLLM port (epode_vllm.py) with the HF port, in three steps (separate processes and environments):
  prompts  <work>            (eval venv, CPU)  32 GSM8K test questions + 4 ~3,000-token prompts (past the 1,024 window),
                                                BOS (id 0) first, as serve_check.py
  vllm     <work> <model dir> (vLLM venv, GPU) greedy 64 new tokens (32 for the long ones), ignore EOS, and the top-1 token
                                                and log-prob of every prompt token (prompt_logprobs=1)
  ref      <work> <ckpt> <port dir> (eval venv, GPU) the HF port's full forward over each prompt and generate(); compares:
           teacher-forced argmax agreement, |delta log-prob| of the prompt tokens, generated tokens and first divergence.
Positive control: the comparison code applied to the HF port against itself must give 100% / 0 / identical."""
import json, os, sys

step, W = sys.argv[1], sys.argv[2]
R = '/opt/keyframe-v12-20261106'

if step == 'prompts':
    from datasets import load_dataset
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
    qs = ['Question: ' + r['question'] + '\nAnswer:' for r in load_dataset('openai/gsm8k', 'main', split='test')][:32]
    ds = load_dataset('openai/gsm8k', 'main', split='train')
    P = [[0] + tok(q, add_special_tokens=False)['input_ids'] for q in qs]
    N = [64] * len(P)
    for k in range(4):
        t = '\n\n'.join(r['question'] + '\n' + r['answer'] for r in ds.select(range(40 * k, 40 * k + 40)))
        P.append([0] + tok(t, add_special_tokens=False)['input_ids'][:3000] + tok('\n\n' + qs[k], add_special_tokens=False)['input_ids'])
        N.append(32)
    json.dump({'prompts': P, 'new': N}, open(os.path.join(W, 'prompts.json'), 'w'))
    print('PROMPTS %d, lengths %d..%d' % (len(P), min(map(len, P)), max(map(len, P))), flush=True)

elif step == 'vllm':
    from vllm import LLM, SamplingParams
    d = json.load(open(os.path.join(W, 'prompts.json')))
    llm = LLM(model=sys.argv[3], dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.6, enable_prefix_caching=False,
              seed=0, max_num_seqs=64)
    sp = [SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, prompt_logprobs=1) for n in d['new']]
    outs = llm.generate([{'prompt_token_ids': p} for p in d['prompts']], sp)
    res = []
    for p, o in zip(d['prompts'], outs):
        top1, lp = [], []
        for j, e in enumerate(o.prompt_logprobs[1:], 1):                  # position j: prediction of prompt token j
            top1.append(next(t for t, v in e.items() if v.rank == 1))
            lp.append(e[p[j]].logprob)
        res.append({'gen': list(o.outputs[0].token_ids), 'top1': top1, 'lp': lp})
    json.dump(res, open(os.path.join(W, 'vllm_out.json'), 'w'))
    print('VLLM_DONE %d prompts, gen0 %s' % (len(res), res[0]['gen'][:10]), flush=True)

elif step == 'ref':
    import torch
    sys.path.insert(0, sys.argv[4]); import modeling_epode as ME   # noqa: F401  (the port lm_eval17 builds)
    sys.path.insert(1, R); import lm_eval17
    torch.backends.cuda.enable_cudnn_sdp(False)
    d = json.load(open(os.path.join(W, 'prompts.json')))
    model = lm_eval17.build_direct(sys.argv[3], R + '/kf7b65_cfg.json').eval()
    ref = []
    with torch.no_grad():
        for p, n in zip(d['prompts'], d['new']):
            ids = torch.tensor([p], device='cuda')
            lg = model(input_ids=ids).logits[0].float().log_softmax(-1)      # (T, V)
            tgt = ids[0, 1:]
            top1 = lg[:-1].argmax(-1).tolist(); lp = lg[:-1].gather(-1, tgt[:, None])[:, 0].tolist()
            o = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False,
                               pad_token_id=0, eos_token_id=None)
            ref.append({'gen': o[0, ids.size(1):].tolist(), 'top1': top1, 'lp': lp})

    def compare(a, b, tag):
        agree = sum(x == y for ra, rb in zip(a, b) for x, y in zip(ra['top1'], rb['top1']))
        tot = sum(len(r['top1']) for r in a)
        dlp = [abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra['lp'], rb['lp'])]
        nll_a = -sum(x for r in a for x in r['lp']) / tot; nll_b = -sum(x for r in b for x in r['lp']) / tot
        first = [next((j for j, (x, y) in enumerate(zip(ra['gen'], rb['gen'])) if x != y), None) for ra, rb in zip(a, b)]
        same = sum(f is None for f in first)
        lng = [ra['top1'][1024:] for ra in a[32:]]; lngb = [rb['top1'][1024:] for rb in b[32:]]
        agree_long = sum(x == y for la, lb in zip(lng, lngb) for x, y in zip(la, lb)) / max(1, sum(map(len, lng)))
        r = {'tag': tag, 'argmax_agree': agree / tot, 'argmax_agree_past_1024': agree_long, 'positions': tot,
             'mean_abs_dlogprob': sum(dlp) / len(dlp), 'max_abs_dlogprob': max(dlp), 'nll_a': nll_a, 'nll_b': nll_b,
             'gen_identical': same, 'gen_n': len(a), 'first_divergence': first}
        print('PARITY_%s %s' % (tag, json.dumps(r)), flush=True)
        return r

    ctrl = compare(ref, ref, 'CONTROL')
    assert ctrl['argmax_agree'] == 1 and ctrl['mean_abs_dlogprob'] == 0 and ctrl['gen_identical'] == ctrl['gen_n']
    vo = json.load(open(os.path.join(W, 'vllm_out.json')))
    r = compare(ref, vo, 'VLLM_VS_HF')
    json.dump({'control': ctrl, 'vllm_vs_hf': r}, open(os.path.join(W, 'parity.json'), 'w'), indent=1)
