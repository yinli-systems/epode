"""Same 50 everyday prompts and the same decoding as gen50.py, for public Hugging Face base models.
greedy: argmax; sampled: temperature 0.7, top-p 0.9, repetition penalty 1.15 on the last 64 generated tokens, seed 1234.
Up to 160 new tokens, cut at three blank lines (or at the model's end-of-text token). The tokenizer's own BOS rule is used.
usage: hf_gen50.py REPO NAME prompts.json out.jsonl"""
import json, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
repo, name, pp, out = sys.argv[1:5]; MAX, STOP = 160, '\n\n\n'
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map='cuda').eval()
P = json.load(open(pp)); eos = {tok.eos_token_id} if tok.eos_token_id is not None else set()


@torch.no_grad()
def decode(ids, sample, g=None):
    x = torch.tensor([ids], device='cuda'); past = None; outt = []; inp = x
    for _ in range(MAX):
        o = model(input_ids=inp, past_key_values=past, use_cache=True); past = o.past_key_values
        logits = o.logits[0, -1].float()
        if sample:
            for t in set(outt[-64:]): logits[t] = logits[t] / 1.15 if logits[t] > 0 else logits[t] * 1.15
            p = torch.softmax(logits / 0.7, -1); sp, si = p.sort(descending=True); keep = sp.cumsum(0) - sp < 0.9
            nxt = int(si[keep][torch.multinomial(sp[keep] / sp[keep].sum(), 1, generator=g)])
        else:
            nxt = int(logits.argmax())
        if nxt in eos: break
        outt.append(nxt); inp = torch.tensor([[nxt]], device='cuda')
        if STOP in tok.decode(outt[-12:]): break
    return tok.decode(outt, skip_special_tokens=True).split(STOP)[0]


t0 = time.time(); g = torch.Generator(device='cuda'); g.manual_seed(1234)
with open(out, 'w') as f:
    for p in P:
        ids = tok(p['prompt'])['input_ids']
        f.write(json.dumps(dict(model=name, repo=repo, id=p['id'], cat=p['cat'], prompt=p['prompt'], greedy=decode(ids, False), sampled=decode(ids, True, g)), ensure_ascii=False) + '\n')
print('HFGEN50_DONE', name, round(time.time() - t0), 's', flush=True)
