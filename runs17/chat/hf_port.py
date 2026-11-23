"""Hugging Face (EpodeForCausalLM) models for Epode Verse 1B and Epode Canto 3.3B, for lm-eval and chat generation.

Verse 1B is the 7B's architecture family (kf12_model.Model12: tied head, input scaled by sqrt(d)), so hf/modeling_epode.py
loads it as is. Canto 3.3B (Keyframe E06) is keyframe_train_take5_v4.Model: untied head and an unscaled input embedding.
Instead of copying the 1,300-line port, this module loads hf/modeling_epode.py with three textual patches:
  * EpodeConfig gets `emb_scale` (None = sqrt(d), the old behaviour); every `c.d ** .5` becomes that value
  * the head is tied only when config.tie_word_embeddings is true
Each patch must match exactly once, so a change of the upstream file fails loudly instead of silently.

Tokenizers (PreTrainedTokenizerFast):
  * verse1b: tok/bpe49152.json; <|eot|> = 0 is BOS / EOS / pad (as in pretraining)
  * canto3b: tiktoken cl100k_base converted to a tokenizer.json, plus <|im_start|> 100264 / <|im_end|> 100265 (the ids
    E06's earlier SFT used; cl100k_base itself never emits them); <|endoftext|> 100257 is BOS / EOS / pad
"""
import importlib.util, json, math, os, sys, tempfile
import torch

R = '/opt/keyframe-v12-20261106'
UPSTREAM = os.path.join(R, 'hf', 'modeling_epode.py')
PATCHES = [
    ("rope_theta_global=0.0, softcap=30.0, bos_token_id=0,", "rope_theta_global=0.0, softcap=30.0, emb_scale=None, bos_token_id=0,"),
    ("self.max_position_embeddings = seq\n", "self.max_position_embeddings = seq\n        self.emb_scale = emb_scale\n"),
    ("        s.head.weight = s.emb.weight\n        s.post_init()", "        if c.tie_word_embeddings:\n            s.head.weight = s.emb.weight\n        s.post_init()"),
]
SCALE_OLD, SCALE_NEW = 'c.d ** .5', '(c.emb_scale or c.d ** .5)'
# The fused Triton paths of the port use power-of-two block shapes over d (7B: 2048); Verse (1280) and Canto (1536) fail to
# compile there, so these models run the plain torch path (parity_chat.py: PARITY_OK on that path).
for _k in ('EPODE_FUSED_PREFILL', 'EPODE_FUSED_STEP', 'EPODE_MOE_FUSED', 'EPODE_FAST_GEN'):
    os.environ.setdefault(_k, '0')
_mod = None


def modeling():
    """The patched modeling_epode module (written once to a temp dir and imported under its usual name)."""
    global _mod
    if _mod is not None:
        return _mod
    src = open(UPSTREAM).read()
    for old, new in PATCHES:
        assert src.count(old) == 1, f'patch anchor not found exactly once: {old[:60]!r}'
        src = src.replace(old, new)
    n = src.count(SCALE_OLD)
    assert n == 3, f'expected 3 embedding-scale sites, found {n}'
    src = src.replace(SCALE_OLD, SCALE_NEW)
    d = tempfile.mkdtemp(prefix='epode_hf_')
    p = os.path.join(d, 'modeling_epode.py')
    open(p, 'w').write(src)
    spec = importlib.util.spec_from_file_location('modeling_epode', p)
    _mod = importlib.util.module_from_spec(spec); sys.modules['modeling_epode'] = _mod; spec.loader.exec_module(_mod)
    return _mod


KINDS = {
    'verse1b': dict(cfg=os.path.join(R, 'kf14_A_cfg.json'), tied=True, emb_scale=None, eot=0),
    'canto3b': dict(cfg=None, tied=False, emb_scale=1.0, eot=100257),
    'saga7b': dict(cfg=os.path.join(R, 'kf7b65_cfg.json'), tied=True, emb_scale=None, eot=0),
}
CFG_KEYS = ('d', 'n_layer', 'n_head', 'n_kv', 'head_dim', 'n_dense', 'dense_ff', 'n_exp', 'exp_ff', 'shared_ff', 'seq',
            'window', 'global_every', 'rope_theta', 'softcap')


def config_for(kind, ck):
    """EpodeConfig for a checkpoint dict (training .pt: model / cfg / rope)."""
    M = modeling(); k = KINDS[kind]
    cfg = json.load(open(k['cfg'])) if k['cfg'] else dict(ck['cfg'])
    rope_g = float((ck.get('rope') or {}).get('theta_global', 0.0) or 0.0)
    if kind in ('verse1b', 'saga7b'):
        rope_g = 0.0                        # Verse was trained and scored with K.ROPE['theta_global'] = 0 (kf12 path)
    kw = {x: cfg[x] for x in CFG_KEYS if x in cfg}
    return M.EpodeConfig(vocab_size=cfg['vocab'], moe_top_k=cfg['top_k'], rope_theta_global=rope_g, emb_scale=k['emb_scale'],
                         tie_word_embeddings=k['tied'], bos_token_id=k['eot'], eos_token_id=k['eot'], pad_token_id=k['eot'], **kw)


def build(kind, ckpt, device='cuda'):
    """bf16 EpodeForCausalLM from a training checkpoint (norms, router, lambdas and MoE biases in fp32, as lm_eval17.build_direct)."""
    M = modeling()
    ck = torch.load(ckpt, map_location='cpu', mmap=True, weights_only=False)
    conf = config_for(kind, ck)
    sd = {k.replace('emb.base.', 'emb.'): v for k, v in ck['model'].items() if not k.endswith('.load') and not k.startswith('mtp_')}
    if KINDS[kind]['tied']:
        sd.pop('head.weight', None)
    old = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device):
            hf = M.EpodeForCausalLM(conf)
    finally:
        torch.set_default_dtype(old)
    for n, p in hf.named_parameters():
        if p.dim() < 2 or n.endswith('router'):
            p.data = p.data.float()
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    if KINDS[kind]['tied']:
        missing = [m for m in missing if m != 'head.weight']
    if missing or unexpected:
        raise SystemExit(f'{kind}: checkpoint does not match the HF port: missing {missing[:4]} unexpected {unexpected[:4]}')
    for n, b in hf.named_buffers():
        if n.endswith('ffn.bias') and n in sd:
            b.data = sd[n].float().to(device)
    if KINDS[kind]['tied']:
        assert hf.head.weight.data_ptr() == hf.emb.weight.data_ptr()
    else:
        assert hf.head.weight.data_ptr() != hf.emb.weight.data_ptr()
    return hf.eval()


def cl100k_tokenizer_file(out_dir='/opt/chat17/tok_cl100k'):
    """tokenizer.json for cl100k_base (+ <|im_start|> / <|im_end|> at 100264 / 100265), built once with transformers' converter."""
    path = os.path.join(out_dir, 'tokenizer.json')
    if os.path.exists(path):
        return path
    import tiktoken
    from transformers.integrations.tiktoken import convert_tiktoken_to_fast
    enc = tiktoken.get_encoding('cl100k_base')
    os.makedirs(out_dir, exist_ok=True)
    convert_tiktoken_to_fast(enc, out_dir)
    t = json.load(open(path))
    have = {a['id'] for a in t['added_tokens']}
    for i, s in ((100264, '<|im_start|>'), (100265, '<|im_end|>')):
        if i not in have:
            t['added_tokens'].append(dict(id=i, content=s, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True))
            t['model']['vocab'][s] = i
    json.dump(t, open(path, 'w'), ensure_ascii=False)
    return path


def tokenizer(kind):
    from transformers import PreTrainedTokenizerFast
    if kind in ('verse1b', 'saga7b'):
        return PreTrainedTokenizerFast(tokenizer_file=os.path.join(R, 'tok' if kind == 'verse1b' else 'tok17', 'bpe49152.json' if kind == 'verse1b' else 'bpe65536_r1.json'),
                                       bos_token='<|eot|>', eos_token='<|eot|>', pad_token='<|eot|>')
    return PreTrainedTokenizerFast(tokenizer_file=cl100k_tokenizer_file(), bos_token='<|endoftext|>',
                                   eos_token='<|endoftext|>', pad_token='<|endoftext|>')
