"""Reference for the laptop port: the server's own model code (bf16, full-precision weights) on the first N everyday
prompts: greedy text, and the top-5 next tokens with logits after the prompt. Small and short; capped GPU memory.
usage: ref7b.py CKPT prompts.json out.json N MEM_FRAC"""
import json, sys, time, torch
sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17'); sys.path.insert(0, '/opt/剪辑小模型'); sys.path.insert(0, '/opt/keyframe-v12-20261106')
ck, pp, out, n, frac = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
torch.cuda.set_per_process_memory_fraction(frac); torch.backends.cuda.enable_cudnn_sdp(False)
from transformers import PreTrainedTokenizerFast
from lm_eval17 import build_direct
R = '/opt/keyframe-v12-20261106'
tok = PreTrainedTokenizerFast(tokenizer_file=R + '/tok17/bpe65536_r1.json', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
model = build_direct(ck, R + '/kf7b65_cfg.json').eval(); EOT = tok.convert_tokens_to_ids('<|eot|>'); res = []; t0 = time.time()
with torch.no_grad():
    for p in json.load(open(pp))[:n]:
        ids = [EOT] + tok(p['prompt'], add_special_tokens=False)['input_ids']; x = torch.tensor([ids], device='cuda'); past = None; outt = []; first = None; inp = x
        for _ in range(160):
            o = model(input_ids=inp, past_key_values=past, use_cache=True); past = o.past_key_values; lg = o.logits[0, -1].float()
            if first is None: v, i = lg.topk(5); first = [[int(a), round(float(b), 3)] for a, b in zip(i, v)]
            nxt = int(lg.argmax())
            if nxt == EOT: break
            outt.append(nxt); inp = torch.tensor([[nxt]], device='cuda')
            if '\n\n\n' in tok.decode(outt[-12:]): break
        res.append(dict(id=p['id'], greedy=tok.decode(outt).split('\n\n\n')[0], tokens=outt, first=first))
json.dump(res, open(out, 'w'), ensure_ascii=False); print('REF7B_DONE', len(res), 'prompts', round(time.time() - t0), 's', flush=True)
