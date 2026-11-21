"""Epode checkpoint -> Hugging Face release folder (AutoModelForCausalLM with trust_remote_code):
config.json (EpodeConfig + auto_map), safetensors (2-D weights bf16; norms, router, value-residual lambdas and balancing
biases fp32, as every score was measured), tokenizer.json with a BOS post-processor, tokenizer_config.json,
generation_config.json, and the shared remote code from release/epode_hf/.

  note   SRC = folder with model.safetensors + config.json (the v14 Note export: tensors under the training names)
  verse  SRC = training checkpoint .pt (model / cfg), kf12 family: tied head, input * sqrt(d), no separate global RoPE base
  canto  SRC = training checkpoint .pt (model / cfg / rope), E06 family: untied head, unscaled input, global RoPE base 1e6
usage: export_release.py note|verse|canto SRC OUT_DIR [--tokenizer bpe49152.json]"""
import argparse, json, os, shutil, sys
import torch
from safetensors.torch import save_file, load_file

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, 'epode_hf')
sys.path.insert(0, PKG)
from configuration_epode import EpodeConfig

KEYS = ('d', 'n_layer', 'n_head', 'n_kv', 'head_dim', 'n_dense', 'dense_ff', 'n_exp', 'exp_ff', 'shared_ff', 'seq',
        'window', 'global_every', 'rope_theta', 'softcap')
KINDS = {
    'note': dict(tied=True, emb_scale=None, eot=0, eot_str='<|eot|>'),
    'verse': dict(tied=True, emb_scale=None, eot=0, eot_str='<|eot|>'),
    'canto': dict(tied=False, emb_scale=1.0, eot=100257, eot_str='<|endoftext|>'),
}


def cl100k_tokenizer(out_dir):
    """cl100k_base as tokenizer.json (transformers' tiktoken converter for the BPE), with the special tokens at tiktoken's
    own ids (the converter numbers them consecutively from 100256, which is wrong for cl100k: <|endoftext|> is 100257)
    plus <|im_start|> 100264 / <|im_end|> 100265; checked token for token against tiktoken on sample text."""
    import tiktoken
    from tokenizers import Tokenizer
    from transformers.integrations.tiktoken import convert_tiktoken_to_fast
    enc = tiktoken.get_encoding('cl100k_base')
    convert_tiktoken_to_fast(enc, out_dir)
    for f in ('tokenizer_config.json', 'special_tokens_map.json', 'tiktoken'):
        q = os.path.join(out_dir, f)
        if os.path.isdir(q):
            shutil.rmtree(q)
        elif os.path.exists(q):
            os.remove(q)
    p = os.path.join(out_dir, 'tokenizer.json'); t = json.load(open(p))
    special = dict(enc._special_tokens); special.update({'<|im_start|>': 100264, '<|im_end|>': 100265})
    t['added_tokens'] = [dict(id=i, content=c, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
                         for c, i in sorted(special.items(), key=lambda x: x[1])]
    v = t['model']['vocab']
    for c in list(v):
        if c in special:
            del v[c]
    assert len(v) == len(enc._mergeable_ranks) and max(v.values()) < min(special.values()), (len(v), max(v.values()))
    # tokenizers renumbers added tokens consecutively after the model vocabulary, so the special tokens go into the
    # vocabulary itself at their ids, and the unused ids between them get reserved placeholders (ids 0..100276 contiguous)
    top = max(special.values())
    used = set(v.values()) | set(special.values())
    for i in range(len(enc._mergeable_ranks), top + 1):
        if i not in used:
            v[f'<|reserved_{i}|>'] = i
    v.update(special)
    assert sorted(v.values()) == list(range(top + 1))
    json.dump(t, open(p, 'w'), ensure_ascii=False)
    tk = Tokenizer.from_file(p)
    for c, i in special.items():
        assert tk.token_to_id(c) == i, (c, tk.token_to_id(c), i)
    sample = ('The mitochondrion is the powerhouse of the cell. 线粒体是细胞的能量工厂。\n\ndef f(x):\n    return x ** 2  # 😀\n'
              'Question: 12 + 30 = ?\nAnswer: 42\n答案：B\n  \t trailing   ')
    assert tk.encode(sample, add_special_tokens=False).ids == enc.encode_ordinary(sample), 'cl100k mismatch vs tiktoken'
    assert tk.encode('x<|endoftext|>y', add_special_tokens=False).ids == enc.encode('x<|endoftext|>y', allowed_special='all')
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=KINDS); ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--tokenizer', help='tokenizer.json for note / verse (49,152-token BPE)')
    a = ap.parse_args(); k = KINDS[a.kind]
    os.makedirs(a.out, exist_ok=False)
    if a.kind == 'note':
        meta = json.load(open(os.path.join(a.src, 'config.json')))
        cfg = meta if 'vocab' in meta else next(v for v in meta.values() if isinstance(v, dict) and 'vocab' in v)
        sd = load_file(os.path.join(a.src, 'model.safetensors')); rope_g = 0.0
    else:
        ck = torch.load(a.src, map_location='cpu', mmap=True, weights_only=False)
        cfg, sd = dict(ck['cfg']), ck['model']
        rope_g = 0.0 if a.kind == 'verse' else float((ck.get('rope') or {}).get('theta_global', 0.0) or 0.0)
        if a.kind == 'canto':
            assert rope_g == 1e6, rope_g
    conf = EpodeConfig(vocab_size=cfg['vocab'], moe_top_k=cfg['top_k'], rope_theta_global=rope_g, emb_scale=k['emb_scale'],
                       tie_word_embeddings=k['tied'], bos_token_id=k['eot'], eos_token_id=k['eot'], pad_token_id=k['eot'],
                       **{x: cfg[x] for x in KEYS if x in cfg}).to_dict()
    conf.update(architectures=['EpodeForCausalLM'], model_type='epode', torch_dtype='bfloat16',
                auto_map={'AutoConfig': 'configuration_epode.EpodeConfig', 'AutoModelForCausalLM': 'modeling_epode.EpodeForCausalLM'})
    for x in ('transformers_version', '_name_or_path'):
        conf.pop(x, None)
    json.dump(conf, open(os.path.join(a.out, 'config.json'), 'w'), indent=1)
    sd = {n.replace('emb.base.', 'emb.'): v for n, v in sd.items()
          if not n.endswith('.load') and not n.startswith('mtp_') and not (k['tied'] and n == 'head.weight')}
    shards, cur, size = [], {}, 0
    for n in sorted(sd):
        t = sd[n].contiguous()
        t = t.float() if (t.dim() < 2 or n.endswith('ffn.router')) else t.to(torch.bfloat16)
        cur[n] = t.clone(); size += t.numel() * t.element_size()
        if size >= 4 * 2 ** 30:
            shards.append(cur); cur, size = {}, 0
    if cur:
        shards.append(cur)
    total = sum(t.numel() for s in shards for t in s.values())
    if len(shards) == 1:
        save_file(shards[0], os.path.join(a.out, 'model.safetensors'), metadata={'format': 'pt'})
    else:
        index = {}
        for i, s in enumerate(shards):
            fn = 'model-%05d-of-%05d.safetensors' % (i + 1, len(shards))
            save_file(s, os.path.join(a.out, fn), metadata={'format': 'pt'}); index.update({n: fn for n in s})
        nbytes = sum(t.numel() * t.element_size() for s in shards for t in s.values())
        json.dump({'metadata': {'total_size': nbytes}, 'weight_map': index},
                  open(os.path.join(a.out, 'model.safetensors.index.json'), 'w'), indent=1)
    # tokenizer: documents start with the end-of-text token, so the post-processor prepends it (add_special_tokens=False skips it)
    tp = os.path.join(a.out, 'tokenizer.json')
    if a.kind == 'canto':
        cl100k_tokenizer(a.out)
    else:
        shutil.copy(a.tokenizer, tp)
    t = json.load(open(tp))
    t['post_processor'] = {'type': 'TemplateProcessing', 'single': [{'SpecialToken': {'id': k['eot_str'], 'type_id': 0}},
                           {'Sequence': {'id': 'A', 'type_id': 0}}], 'pair': [{'SpecialToken': {'id': k['eot_str'], 'type_id': 0}},
                           {'Sequence': {'id': 'A', 'type_id': 0}}, {'Sequence': {'id': 'B', 'type_id': 1}}],
                           'special_tokens': {k['eot_str']: {'id': k['eot_str'], 'ids': [k['eot']], 'tokens': [k['eot_str']]}}}
    assert any(x['id'] == k['eot'] and x['content'] == k['eot_str'] for x in t['added_tokens']), 'end-of-text token missing'
    json.dump(t, open(tp, 'w'), ensure_ascii=False)
    sp = k['eot_str']
    json.dump(dict(tokenizer_class='PreTrainedTokenizerFast', bos_token=sp, eos_token=sp, pad_token=sp, model_max_length=cfg['seq'],
                   clean_up_tokenization_spaces=False, model_input_names=['input_ids', 'attention_mask']), open(os.path.join(a.out, 'tokenizer_config.json'), 'w'), indent=1)
    json.dump(dict(bos_token_id=k['eot'], eos_token_id=k['eot'], pad_token_id=k['eot']),
              open(os.path.join(a.out, 'generation_config.json'), 'w'), indent=1)
    for f in ('configuration_epode.py', 'modeling_epode.py'):
        shutil.copy(os.path.join(PKG, f), os.path.join(a.out, f))
    print('EXPORT_OK', a.kind, 'tensors', len(sd), 'params %.4fB' % (total / 1e9), 'shards', len(shards), '->', a.out, flush=True)


if __name__ == '__main__':
    main()
