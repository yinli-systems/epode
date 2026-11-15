# Everyday-life free generation from a Saga 7B checkpoint on the CPU only (2026-11-15): the eval pod's GPU stays with the
# scoring queue. Model: the pure-PyTorch HF port (hf17/modeling_epode.py.loop_20261114, no Triton), fp32 on the CPU, the
# MoE balancing biases exact, as lm_eval17.build_direct does on the GPU. Each prompt: greedy and one sample (T 0.7, top-p 0.9).
# usage: GEN_CKPT=<f16.pt> GEN_OUT=<json> GEN_THREADS=32 python gen_cpu36.py
import os, sys, json, time, shutil, tempfile, torch
R = '/opt/keyframe-v12-20261106'
d = tempfile.mkdtemp(prefix='epode_cpu_'); shutil.copy(R + '/hf17/modeling_epode.py.loop_20261114', d + '/modeling_epode.py')
sys.path[:0] = [d, R]
from modeling_epode import EpodeForCausalLM, EpodeConfig
from tokenizers import Tokenizer
torch.set_num_threads(int(os.environ.get('GEN_THREADS', '32'))); torch.manual_seed(0)
tok = Tokenizer.from_file(R + '/tok17/bpe65536_r1.json'); cfg = json.load(open(R + '/kf7b65_cfg.json'))
ck = os.environ['GEN_CKPT']; t0 = time.time()
sd = torch.load(ck, map_location='cpu', mmap=True, weights_only=False)['model']
sd = {k.replace('emb.base.', 'emb.'): v for k, v in sd.items() if not k.endswith('.load') and k != 'head.weight' and not k.startswith('mtp_')}
m = EpodeForCausalLM(EpodeConfig(vocab_size=cfg['vocab'], moe_top_k=cfg['top_k'], **{k: v for k, v in cfg.items() if k not in ('vocab', 'aux_alpha', 'top_k')}))
miss, unexp = m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
miss = [x for x in miss if x != 'head.weight']
if miss or unexp: raise SystemExit(f'checkpoint does not match the port: {miss[:4]} {unexp[:4]}')
for n, b in m.named_buffers():
    if n.endswith('ffn.bias') and n in sd: b.data = sd[n].float()
m = m.float().eval(); print('loaded', round(time.time() - t0), 's', flush=True)
P = [
 ('breakfast', "Every morning before work, I make breakfast for my two kids. First, I"),
 ('flowers', "How to keep cut flowers fresh for longer\n\n"),
 ('plants', "My neighbour asked me to water her plants while she is away for two weeks. Here is the list I wrote so I would not forget anything:\n1."),
 ('groceries', "Ten simple ways to save money on groceries:\n1."),
 ('rain', "It started raining just as I left the supermarket, and I had forgotten my umbrella. So I"),
 ('battery', "Q: My phone battery runs out very quickly. What can I do?\nA:"),
 ('washer', "The washing machine started making a loud banging noise during the spin cycle. The most likely reason is"),
 ('letter', "Dear Sam,\n\nThank you for inviting me to your birthday party on Saturday. Unfortunately,"),
 ('zh_clean', "周末在家大扫除，可以按照下面的顺序来：第一，"),
 ('zh_guest', "第一次去朋友家做客，应该注意哪些礼仪？首先，"),
 ('zh_late', "早上起晚了，我一边刷牙一边想今天的安排。"),
 ('zh_cook', "如何在家做一碗好吃的西红柿鸡蛋面？首先，"),
]
@torch.no_grad()
def gen(ids, n, temp):
    x = torch.tensor([ids]); out = []; past = None
    for _ in range(n):
        try:
            r = m(input_ids=x, past_key_values=past, use_cache=True, logits_to_keep=1); past = r.past_key_values
        except Exception:
            r = m(input_ids=torch.tensor([ids + out]), logits_to_keep=1); past = None
        lg = r.logits[0, -1].float()
        if temp == 0: nt = int(lg.argmax())
        else:
            p = torch.softmax(lg / temp, -1); sp, si = p.sort(descending=True); c = sp.cumsum(0); sp[c - sp > 0.9] = 0
            nt = int(si[torch.multinomial(sp / sp.sum(), 1)])
        if nt == 0: break
        out.append(nt); x = torch.tensor([[nt]]) if past is not None else None
    return out
res = []
for name, p in P:
    ids = [0] + tok.encode(p).ids
    for temp, n in ((0, 200), (0.7, 200)):
        t = time.time(); o = gen(ids, n, temp); s = tok.decode(o)
        res.append({'name': name, 'temp': temp, 'prompt': p, 'out': s, 's': round(time.time() - t, 1), 'tokens': len(o)})
        print('###', name, 'T=', temp, len(o), 'tok', round(time.time() - t, 1), 's\n' + p + '⟦' + s + '⟧', flush=True)
        json.dump(res, open(os.environ['GEN_OUT'], 'w'), ensure_ascii=False, indent=1)
print('GEN_DONE', round(time.time() - t0), flush=True)
