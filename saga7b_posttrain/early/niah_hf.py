"""Same NIAH prompts as niah.py (en/zh, 8k & 16k, 5 depths) through the HF/torch path (hf_port.build, no RoPE scaling),
to check whether vLLM inference matches. usage: niah_hf.py CKPT.pt OUT.json"""
import json, random, sys, os, re, torch
for k in ("EPODE_FUSED_PREFILL", "EPODE_FUSED_STEP", "EPODE_MOE_FUSED", "EPODE_FAST_GEN", "EPODE_FUSED_ATTN"): os.environ[k] = "1"
import hf_port, chat_format as CF
from datasets import load_dataset
CK, OUT = sys.argv[1], sys.argv[2]
enc = CF.encoder('saga7b'); E = lambda s: enc(s)
sq = load_dataset('rajpurkar/squad', split='validation'); ctxs = list(dict.fromkeys(sq['context'])); rnd = random.Random(7)
zh = [l.strip() for f in ['empathy_zh', 'zh_chat'] for l in open(f'/opt/chat17/evalsets/{f}.jsonl')]
def hay(pool, target):
    out, n = [], 0
    while n < target - 120:
        p = rnd.choice(pool); out.append(p); n += len(E(p)) + 2
    return out
model = hf_port.build('saga7b', CK, device='cuda'); model.config.seq = 32768; model.config.max_position_embeddings = 32768
model.config.rope_theta_global = 0.0
res, rows = {}, []
for L in [4096, 8192, 16384]:
    for lang in ['en', 'zh']:
        for d in [0.1, 0.3, 0.5, 0.7, 0.9]:
            key = f"{rnd.choice(['AZURE','TITAN','NOVA','EMBER','ONYX'])}-{rnd.randint(1000,9999)}-{rnd.choice(['KILO','DELTA','APEX','ORBIT'])}"
            if lang == 'en':
                needle = f"Important record: the vault passkey for Project Lumen is {key}. Remember it."; q = "\n\nWhat is the vault passkey for Project Lumen? Reply with the passkey only."; parts = hay(ctxs, L)
            else:
                needle = f"重要记录：流明计划的金库口令是 {key}。请记住它。"; q = "\n\n流明计划的金库口令是什么？只回答口令。"; parts = hay(zh, L)
            parts.insert(int(len(parts) * d), needle)
            ids = CF.prompt_ids('saga7b', [{'role': 'user', 'content': "\n\n".join(parts) + q}], enc)
            x = torch.tensor([ids], device='cuda')
            with torch.no_grad():
                o = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=32, do_sample=False, eos_token_id=[CF.EOT_ID['saga7b'], CF.END_ID['saga7b']])
            t = enc.decode(o[0, len(ids):].tolist()) if hasattr(enc, 'decode') else str(o[0, len(ids):].tolist())
            hit = key in t; k = f'{lang}_{L//1024}k'; s = res.setdefault(k, [0, 0]); s[0] += hit; s[1] += 1
            rows.append(dict(L=L, lang=lang, depth=d, ntok=len(ids), hit=hit, reply=t[:120])); print(L, lang, d, hit, repr(t[:80]), flush=True)
json.dump(dict(summary={k: round(100 * a / b, 1) for k, (a, b) in res.items()}, rows=rows), open(OUT, 'w'), ensure_ascii=False, indent=1)
print('NIAH_HF', {k: round(100 * a / b, 1) for k, (a, b) in res.items()})
