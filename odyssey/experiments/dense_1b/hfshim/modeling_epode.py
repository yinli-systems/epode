"""Shim for scoring all-dense Epode checkpoints: loads the shared modeling_epode.py unchanged and drops 'router' from the
fp32-keep lists (a dense model has no router module, and transformers refuses a strict keep-list entry that matches nothing)."""
import importlib.util, sys
_spec = importlib.util.spec_from_file_location('_epode_real', '/opt/pretrain_next/evalsci/models/verse_base/modeling_epode.py')
_m = importlib.util.module_from_spec(_spec); sys.modules['_epode_real'] = _m; _spec.loader.exec_module(_m)
for _n in dir(_m):
    if not _n.startswith('__'):
        globals()[_n] = getattr(_m, _n)
for _attr in ('_keep_in_fp32_modules_strict', '_keep_in_fp32_modules'):
    _v = getattr(_m.EpodeForCausalLM, _attr, None)
    if _v:
        setattr(_m.EpodeForCausalLM, _attr, [x for x in _v if x != 'router'] or None)
