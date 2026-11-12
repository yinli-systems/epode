"""The 50 everyday prompts on a 7B training checkpoint, beside the trainer (bf16 weights, capped GPU memory), with the
same decoding as gen50.py / hf_gen50.py: greedy, and sampled (temperature 0.7, top-p 0.9, repetition penalty 1.15 on
the last 64 generated tokens, seed 1234); up to 160 new tokens, cut at three blank lines.
usage: gen7b50.py CKPT NAME prompts.json out.jsonl MEM_FRAC"""
import json, sys, time, torch
sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17'); sys.path.insert(0, '/opt/剪辑小模型')
ck, name, pp, out, frac = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
torch.cuda.set_per_process_memory_fraction(frac); torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import PreTrainedTokenizerFast
from lm_eval17 import build_direct
R = '/opt/keyframe-v12-20261106'
tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
model = build_direct(ck, R + '/kf7b65_cfg.json').eval()
MAX, STOP, EOT = 160, '\n\n\n', tok.convert_tokens_to_ids('<|eot|>')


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
        if nxt == EOT: break
        outt.append(nxt); inp = torch.tensor([[nxt]], device='cuda')
        if STOP in tok.decode(outt[-12:]): break
    return tok.decode(outt).split(STOP)[0]


P = json.load(open(pp)); t0 = time.time(); g = torch.Generator(device='cuda'); g.manual_seed(1234)
with open(out, 'w') as f:
    for p in P:
        ids = [EOT] + tok(p['prompt'], add_special_tokens=False)['input_ids']
        f.write(json.dumps(dict(model=name, id=p['id'], cat=p['cat'], prompt=p['prompt'], greedy=decode(ids, False), sampled=decode(ids, True, g)), ensure_ascii=False) + '\n')
print('GEN7B50_DONE', name, round(time.time() - t0), 's', flush=True)
