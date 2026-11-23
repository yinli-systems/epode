"""Verse 1B / Canto 3.3B training checkpoint -> HF-style directory for vLLM (tools/vllm_epode plugin) and HF loading:
config.json from hf_port.config_for (emb_scale, tie_word_embeddings), bf16 safetensors with small tensors / routers in
fp32 (as hf_port.build), tokenizer.json + tokenizer_config.json (chat template included for chat checkpoints).
usage: export_small.py verse1b|canto3b|saga7b CKPT.pt OUT_DIR"""
import json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from safetensors.torch import save_file
import hf_port, chat_format

kind, ck, out = sys.argv[1:4]
os.makedirs(out, exist_ok=False)
c = torch.load(ck, map_location='cpu', mmap=True, weights_only=False)
conf = hf_port.config_for(kind, c).to_dict()
conf.update(architectures=['EpodeForCausalLM'], model_type='epode', torch_dtype='bfloat16')
json.dump(conf, open(os.path.join(out, 'config.json'), 'w'), indent=1)
tied = hf_port.KINDS[kind]['tied']
sd = {k.replace('emb.base.', 'emb.'): v for k, v in c['model'].items()
      if not k.endswith('.load') and not k.startswith('mtp_') and not (tied and k == 'head.weight')}
shards, cur, size = [], {}, 0
for k in sorted(sd):
    t = sd[k].contiguous()
    t = t.float() if (t.dim() < 2 or k.endswith('ffn.router')) else t.to(torch.bfloat16)
    cur[k] = t.clone(); size += t.numel() * t.element_size()
    if size >= 4 * 2 ** 30: shards.append(cur); cur, size = {}, 0
if cur: shards.append(cur)
index = {}
for i, s in enumerate(shards):
    fn = 'model-%05d-of-%05d.safetensors' % (i + 1, len(shards))
    save_file(s, os.path.join(out, fn), metadata={'format': 'pt'}); index.update({k: fn for k in s})
json.dump({'metadata': {}, 'weight_map': index}, open(os.path.join(out, 'model.safetensors.index.json'), 'w'), indent=1)
tokf = (os.path.join(hf_port.R, 'tok', 'bpe49152.json') if kind == 'verse1b' else os.path.join(hf_port.R, 'tok17', 'bpe65536_r1.json')
        if kind == 'saga7b' else hf_port.cl100k_tokenizer_file())
shutil.copy(tokf, os.path.join(out, 'tokenizer.json'))
sp = '<|eot|>' if kind in ('verse1b', 'saga7b') else '<|endoftext|>'
tc = dict(tokenizer_class='PreTrainedTokenizerFast', bos_token=sp, eos_token=sp, pad_token=sp, model_max_length=4096,
          clean_up_tokenization_spaces=False, chat_template=chat_format.JINJA[kind])
json.dump(tc, open(os.path.join(out, 'tokenizer_config.json'), 'w'), indent=1, ensure_ascii=False)
json.dump(dict(bos_token_id=conf['bos_token_id'], eos_token_id=[conf['eos_token_id'], chat_format.END_ID[kind]],
               pad_token_id=conf['pad_token_id']), open(os.path.join(out, 'generation_config.json'), 'w'), indent=1)
n = sum(t.numel() for s in shards for t in s.values())
print('EXPORT_OK', kind, 'tensors', len(index), 'params %.3fB' % (n / 1e9), '->', out, flush=True)
