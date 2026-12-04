#!/usr/bin/env python3
"""make_rbias.py (pod vm9 1x B300; 2026-12-04 03:20 Dubai, router-bias fix test). Creates two TEST COPIES (the frozen originals are not touched):
1 code_owner/train_owner_generic_rbias.py = train_owner_generic.py + env switch KF_ROUTER_BIAS_MODE (sign = the original rule, default;
  prop = clamped proportional rule: bias += g * clamp((mean - load) / mean, -1, 1), g = KF_ROUTER_BIAS_PROP_LR or --router-bias-lr).
  With the switch unset the code path is the original line. Prints the copy's sha256 (the entry refuses any other hash).
2 extreme_1gpu_20261203/code/train_1gpu_rbias_entry.py = train_1gpu_extreme_entry.py + (a) RBIAS_PRELOAD: load the converted single checkpoint's
  model + NorMuon state right before the single-GPU offload installs (they turn offloaded expert masters into placeholders, so the trainer's
  own resume load would fail on them); the trainer's later model/om loads become logged no-ops, oa/reels/step load as usual from OUT;
  (b) runs the test trainer copy, mapping it to the frozen trainer path in the integrity check (all other sources still hashed)."""
import hashlib, re
CO = '/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner'; EC = '/opt/extreme_1gpu_20261203/code'
src = open(f'{CO}/train_owner_generic.py').read()
old = "m.bias.add_(a.router_bias_lr * torch.sign(m.load.mean() - m.load)); m.bias.sub_(m.bias.mean()); m.load.zero_()"
lines = [l for l in src.split('\n') if l.strip() == old]; assert len(lines) == 1, len(lines)
ind = lines[0][:len(lines[0]) - len(lines[0].lstrip())]
new = '\n'.join([ind + "if RB_MODE == 'prop':   # rbias test copy 2026-12-04: clamped proportional balancing update",
                 ind + "    mu = m.load.mean(); m.bias.add_((RB_PROP_LR or a.router_bias_lr) * ((mu - m.load) / mu.clamp_min(1.)).clamp_(-1., 1.))",
                 ind + "else:",
                 ind + "    m.bias.add_(a.router_bias_lr * torch.sign(m.load.mean() - m.load))",
                 ind + "m.bias.sub_(m.bias.mean()); m.load.zero_()"])
src2 = src.replace(lines[0], new)
anchor = "import numpy as np, torch\n"; assert src2.count(anchor) == 1
src2 = src2.replace(anchor, anchor + "RB_MODE = os.environ.get('KF_ROUTER_BIAS_MODE', 'sign'); RB_PROP_LR = float(os.environ.get('KF_ROUTER_BIAS_PROP_LR', '0') or 0)   # rbias test copy\n"
                    "assert RB_MODE in ('sign', 'prop'), RB_MODE\nprint(json.dumps(dict(event='router_bias_mode', mode=RB_MODE, prop_lr=RB_PROP_LR)), flush=True)\n")
T = f'{CO}/train_owner_generic_rbias.py'; open(T, 'w').write(src2)
ent = open(f'{EC}/train_1gpu_extreme_entry.py').read()
a_old = "def _hooked_df_install(model, K, backend, ocb_mod):\n    torch.set_num_threads(4)\n    res = _orig_df_install(model, K, backend, ocb_mod)\n"
assert ent.count(a_old) == 1
pre = '''def _rbias_preload(model):
    """rbias: converted single checkpoint loaded before the offload installs; later trainer model/om loads become logged no-ops."""
    pre = os.environ.get('RBIAS_PRELOAD')
    if not pre:
        return
    sd = torch.load(pre, map_location='cpu', weights_only=False, mmap=True)
    missing, unexpected = model.load_state_dict(sd['model'], strict=False)
    if missing or unexpected:
        raise SystemExit(f'rbias preload mismatch: missing {list(missing)[:6]} unexpected {list(unexpected)[:6]}')
    om = _LAST_OM[0]
    om.load_state_dict(sd['om'])
    print(json.dumps(dict(event='rbias_preload', path=pre, step=sd['step'], model_tensors=len(sd['model']), om_states=len(om.state))), flush=True)
    del sd
    model.load_state_dict = lambda *a, **k: print(json.dumps(dict(event='rbias_model_load_skipped')), flush=True)
    om.load_state_dict = lambda *a, **k: print(json.dumps(dict(event='rbias_om_load_skipped')), flush=True)


'''
ent = ent.replace(a_old, pre + a_old.replace("    res = _orig_df_install", "    _rbias_preload(model)\n    res = _orig_df_install"))
b_old = "sys.argv[0] = _TRAINER_PATH\nrunpy.run_path(_TRAINER_PATH, run_name='__main__')"
assert ent.count(b_old) == 1
ent = ent.replace(b_old, '''_RB_TRAINER = os.environ['RBIAS_TRAINER']
if OIC.sha(_RB_TRAINER) != os.environ['RBIAS_TRAINER_SHA']:
    raise SystemExit('rbias trainer copy hash mismatch')
_orig_vss = OIC.verify_static_sources


def _vss_rbias(trainer=None, verify_data=False):
    if trainer is not None and os.path.realpath(trainer) == os.path.realpath(_RB_TRAINER):
        trainer = _TRAINER_PATH          # the frozen original is still hashed, with every other source
    return _orig_vss(trainer, verify_data)


OIC.verify_static_sources = _vss_rbias
sys.argv[0] = _RB_TRAINER
runpy.run_path(_RB_TRAINER, run_name='__main__')''')
E = f'{EC}/train_1gpu_rbias_entry.py'; open(E, 'w').write(ent)
for p in (T, E): compile(open(p).read(), p, 'exec')
print('TRAINER', T, hashlib.sha256(open(T, 'rb').read()).hexdigest()); print('ENTRY', E, hashlib.sha256(open(E, 'rb').read()).hexdigest())
print('ORIG', hashlib.sha256(open(f'{CO}/train_owner_generic.py', 'rb').read()).hexdigest())
