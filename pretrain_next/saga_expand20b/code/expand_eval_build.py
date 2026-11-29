"""build_direct for expanded / delta / bf16-export virtual checkpoints (used by run_expanded.py and check_step0.py).
Import AFTER the wanted modeling_epode is in sys.modules (lm_eval17 binds EpodeForCausalLM at import)."""
import json, sys, time
import torch
sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17')
lm_eval17 = _orig = None


def install(mod):
    """Bind to an imported lm_eval17 (and its EpodeForCausalLM) and replace its build_direct."""
    global lm_eval17, _orig
    lm_eval17, _orig = mod, mod.build_direct
    mod.build_direct = build_direct


def build_from_sd(sd, cfg):
    """lm_eval17.build_direct after its torch.load (identical body)."""
    sd = {k.replace('emb.base.', 'emb.'): v for k, v in sd.items()
          if not k.endswith('.load') and k != 'head.weight' and not k.startswith('mtp_')}
    old = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device('cuda'):
            hf = lm_eval17.EpodeForCausalLM(lm_eval17.EpodeConfig(vocab_size=cfg['vocab'], moe_top_k=cfg['top_k'],
                                            **{k: v for k, v in cfg.items() if k not in ('vocab', 'aux_alpha', 'top_k')}))
    finally:
        torch.set_default_dtype(old)
    for n, p in hf.named_parameters():
        if p.dim() < 2 or n.endswith('router'):
            p.data = p.data.float()
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    missing = [m for m in missing if m != 'head.weight']
    if missing or unexpected:
        raise SystemExit(f'checkpoint does not match the HF port: missing {missing[:4]} unexpected {unexpected[:4]}')
    for n, b in hf.named_buffers():
        if n.endswith('ffn.bias') and n in sd:
            b.data = sd[n].float().cuda()
    return hf.eval()


def build_direct(ck, cfgp):
    if not ck.endswith('.json'):
        return _orig(ck, cfgp)
    import expand_x24q as X
    j = json.load(open(ck)); t0 = time.time()
    if j.get('full_bf16'):
        raw = torch.load(j['full_bf16'], map_location='cpu', mmap=True, weights_only=False)
        sd, cfg = raw['model'], raw.get('cfg') or X.BASE_CFG
    else:
        spec = j.get('spec')
        cfg = X.expanded_cfg(spec) if spec else X.BASE_CFG
        sd = X.standard_sd(spec, j.get('src', X.X24Q), j.get('delta'))
    cfg = {k: cfg[k] for k in X.BASE_CFG}
    print('RUN_EXPANDED virtual checkpoint', ck, json.dumps(cfg), f'built in {time.time() - t0:.0f} s', flush=True)
    return build_from_sd(sd, cfg)


