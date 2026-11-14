#!/usr/bin/env python3
"""Training checkpoint (.pt, {'model': state dict}) -> HF-style directory for vLLM: config.json (model_type epode,
architectures EpodeForCausalLM), safetensors shards with the HF port's names (emb.base.* -> emb.*; no head.weight, no
mtp_* heads, no *.load counters), tokenizer files. CPU only. Same key filter as lm_eval17.build_direct.
usage: export_hf.py <ckpt.pt> <cfg.json> <tokenizer dir> <out dir (new)>"""
import json, os, shutil, sys
import torch
from safetensors.torch import save_file

ck, cfgp, tokd, out = sys.argv[1:5]
os.makedirs(out, exist_ok=False)
cfg = json.load(open(cfgp))
sd = torch.load(ck, map_location='cpu', mmap=True, weights_only=False)['model']
sd = {k.replace('emb.base.', 'emb.'): v for k, v in sd.items()
      if not k.endswith('.load') and k != 'head.weight' and not k.startswith('mtp_')}
hf = {'architectures': ['EpodeForCausalLM'], 'model_type': 'epode', 'torch_dtype': 'bfloat16', 'tie_word_embeddings': True,
      'vocab_size': cfg['vocab'], 'moe_top_k': cfg['top_k'], 'bos_token_id': 0, 'eos_token_id': 0, 'pad_token_id': 0}
hf.update({k: v for k, v in cfg.items() if k not in ('vocab', 'top_k', 'aux_alpha')})
hf.update({'hidden_size': cfg['d'], 'num_hidden_layers': cfg['n_layer'], 'num_attention_heads': cfg['n_head'],
           'num_key_value_heads': cfg['n_kv'], 'max_position_embeddings': cfg['seq']})
json.dump(hf, open(os.path.join(out, 'config.json'), 'w'), indent=1)
shards, cur, size, LIM = [], {}, 0, 4 * 2 ** 30
for k in sorted(sd):
    t = sd[k].contiguous()
    t = t.float() if (t.dim() < 2 or k.endswith('ffn.router')) else t.to(torch.bfloat16)   # as build_direct: fp32 small
    cur[k] = t.clone(); size += t.numel() * t.element_size()
    if size >= LIM:
        shards.append(cur); cur, size = {}, 0
if cur:
    shards.append(cur)
index = {}
for i, s in enumerate(shards):
    fn = 'model-%05d-of-%05d.safetensors' % (i + 1, len(shards))
    save_file(s, os.path.join(out, fn), metadata={'format': 'pt'})
    index.update({k: fn for k in s})
json.dump({'metadata': {}, 'weight_map': index}, open(os.path.join(out, 'model.safetensors.index.json'), 'w'), indent=1)
for f in os.listdir(tokd):
    shutil.copy(os.path.join(tokd, f), out)
n = sum(t.numel() for s in shards for t in s.values())
print('EXPORT_OK tensors %d params %.3fB shards %d -> %s' % (len(index), n / 1e9, len(shards), out), flush=True)
