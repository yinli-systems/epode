#!/usr/bin/env python3
"""Is the IFEval looping a model problem or an inference-engine problem? (2026-11-22, Canto SFT v0.2)
For K looping IFEval samples (vLLM + tools/vllm_epode plugin, greedy):
  A. teacher-forced parity: the exact chat-template prompt + vLLM's greedy reply through the HF port (torch path, full sequence,
     no KV cache); at every reply position compare HF's argmax with the token vLLM emitted. Under correct greedy decoding they
     must agree (~99%+, bf16 ties aside); agreement that collapses with position means the engine (cache / RoPE / window) is wrong.
  B. HF's own greedy generation (no cache: full recompute every step, up to 160 tokens) of the same prompt: does the model
     itself loop?
usage: loop_diag.py SFT.pt EXPORT_DIR SAMPLES.jsonl [--k 8]"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import hf_port
from transformers import AutoTokenizer

ck, exp, samples = sys.argv[1:4]; K = int(sys.argv[sys.argv.index('--k') + 1]) if '--k' in sys.argv else 8
tok = AutoTokenizer.from_pretrained(exp)
model = hf_port.build('canto3b', ck)
rows = [json.loads(l) for l in open(samples)]
resp = lambda r: r['resps'][0][0] if isinstance(r['resps'][0], list) else r['resps'][0]


def loops(t):
    w = t.split(); g = [' '.join(w[i:i + 8]) for i in range(max(0, len(w) - 8))]
    return bool(g) and len(set(g)) < 0.6 * len(g)


bad = [r for r in rows if loops(resp(r))][:K]
tot_agree = tot = 0
for r in bad:
    prompt = tok.apply_chat_template([{'role': 'user', 'content': r['doc']['prompt']}], tokenize=False, add_generation_prompt=True)
    p_ids = tok.encode(prompt, add_special_tokens=False)
    g_ids = tok.encode(resp(r), add_special_tokens=False)[:600]
    ids = torch.tensor([p_ids + g_ids], device='cuda')
    with torch.inference_mode():
        logits = model(input_ids=ids).logits[0]
    pred = logits[len(p_ids) - 1:len(p_ids) - 1 + len(g_ids)].argmax(-1).tolist()
    agree = [int(a == b) for a, b in zip(pred, g_ids)]
    buckets = {f'{i}-{i + 99}': round(100 * sum(agree[i:i + 100]) / max(1, len(agree[i:i + 100])), 1) for i in range(0, len(agree), 100)}
    tot_agree += sum(agree); tot += len(agree)
    # B: HF greedy, full recompute each step (no KV cache)
    cur = list(p_ids); out = []
    with torch.inference_mode():
        for _ in range(160):
            nxt = int(model(input_ids=torch.tensor([cur], device='cuda')).logits[0, -1].argmax())
            if nxt in (100257, 100265): break
            cur.append(nxt); out.append(nxt)
    hf_text = tok.decode(out)
    print(json.dumps({'prompt': r['doc']['prompt'][:90], 'vllm_vs_hf_argmax_agreement_by_position': buckets,
                      'vllm_reply_start': resp(r)[:120], 'hf_greedy_nocache_start': hf_text[:200], 'hf_greedy_loops': loops(hf_text),
                      'hf_greedy_len_tokens': len(out)}, ensure_ascii=False), flush=True)
print(f'LOOP_DIAG overall vLLM-vs-HF greedy token agreement {100 * tot_agree / max(1, tot):.1f}% over {tot} reply positions')
