#!/usr/bin/env python3
"""Export a 7B training checkpoint (runs7b/main/step_*.pt) as a Hugging Face folder for evaluation elsewhere:
BF16 model.safetensors (no optimizer state), config.json (AutoModelForCausalLM, trust_remote_code), modeling_epode.py,
tokenizer files. the small model of the video-editing model.

Key mapping as in hf/parity2.py: emb.base.weight -> emb.weight; head.weight is tied to the embedding (checked equal, not
stored); router '.load' statistics are not weights. --check loads the folder with AutoModelForCausalLM on CPU and prints
the loss of a short text, so a broken export shows up before anyone copies it.
usage: hf_export18.py <ckpt> <out_dir> [--check]
"""
import hashlib, json, os, shutil, sys
import torch
from safetensors.torch import save_file

R = os.path.dirname(os.path.abspath(__file__))


def main():
    ck, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    c = torch.load(ck, map_location='cpu', mmap=True, weights_only=False)
    m, cfg = c['model'], c['cfg']
    assert torch.equal(m['head.weight'], m['emb.base.weight']), 'head is not tied to the embedding'
    w = {k.replace('emb.base.', 'emb.'): v.to(torch.bfloat16).contiguous() for k, v in m.items()
         if k != 'head.weight' and not k.endswith('.load')}
    save_file(w, f'{out}/model.safetensors', metadata=dict(format='pt', step=str(c['step']), source=os.path.basename(ck)))
    arch = {k: v for k, v in cfg.items() if k not in ('vocab', 'aux_alpha', 'top_k')}
    conf = dict(architectures=['EpodeForCausalLM'], model_type='epode',
                auto_map={'AutoConfig': 'modeling_epode.EpodeConfig', 'AutoModelForCausalLM': 'modeling_epode.EpodeForCausalLM'},
                vocab_size=cfg['vocab'], moe_top_k=cfg['top_k'], **arch, bos_token_id=0, eos_token_id=0, pad_token_id=0,
                tie_word_embeddings=True, torch_dtype='bfloat16', training_step=c['step'],
                note='the small model of the video-editing model; stable-phase checkpoint')
    json.dump(conf, open(f'{out}/config.json', 'w'), indent=1, ensure_ascii=False)
    shutil.copy(f'{R}/hf17/modeling_epode.py', f'{out}/modeling_epode.py')
    shutil.copy(f'{R}/tok17/bpe65536_r1.json', f'{out}/tokenizer.json')
    json.dump(dict(tokenizer_class='PreTrainedTokenizerFast', bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>',
                   model_max_length=cfg['seq'], add_bos_token=True), open(f'{out}/tokenizer_config.json', 'w'), indent=1)
    sums = {}
    for f in sorted(os.listdir(out)):
        h = hashlib.sha256()
        with open(f'{out}/{f}', 'rb') as fh:
            for b in iter(lambda: fh.read(64 << 20), b''):
                h.update(b)
        sums[f] = h.hexdigest()
    open(f'{out}/SHA256SUMS', 'w').write(''.join(f'{v}  {k}\n' for k, v in sums.items()))
    print('EXPORTED', out, {k: os.path.getsize(f'{out}/{k}') for k in sums}, flush=True)
    if '--check' in sys.argv:
        from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast(tokenizer_file=f'{out}/tokenizer.json', bos_token='<|eot|>', eos_token='<|eot|>')
        model = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True, torch_dtype=torch.bfloat16).eval()
        text = ('The mitochondrion is the membrane-bound organelle that produces most of the chemical energy needed to '
                'power the biochemical reactions of the cell. This energy is stored in a molecule called ATP.')
        ids = torch.tensor([[0] + tok.encode(text, add_special_tokens=False)])
        with torch.no_grad():
            lg = model(input_ids=ids).logits.float()
        loss = torch.nn.functional.cross_entropy(lg[0, :-1], ids[0, 1:]).item()
        bpb = loss * (ids.shape[1] - 1) / (len(text.encode()) * 0.6931471805599453)
        print('CHECK tokens', ids.shape[1], 'loss %.3f nats/token, %.3f bits/byte' % (loss, bpb), flush=True)


if __name__ == '__main__':
    main()
