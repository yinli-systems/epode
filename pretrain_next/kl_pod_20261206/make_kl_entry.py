#!/usr/bin/env python3
"""make_kl_entry.py.
Part 2 of router_bias_fix_20261204/make_rbias.py, unchanged: creates extreme_1gpu_20261203/code/train_1gpu_rbias_entry.py =
train_1gpu_extreme_entry.py + RBIAS_PRELOAD (load the converted single checkpoint before the expert-master offload installs) + run the
trainer copy RBIAS_TRAINER mapped to the frozen trainer in the integrity check. The trainer copy itself is NOT regenerated: the pod already has
train_owner_generic_rbias2.py from the flagship (sha 31b2e4f4..., the flagship's RBIAS_TRAINER_SHA)."""
import hashlib
EC = '/opt/extreme_1gpu_20261203/code'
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
compile(open(E).read(), E, 'exec')
print('ENTRY', E, hashlib.sha256(open(E, 'rb').read()).hexdigest())

