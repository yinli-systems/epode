#!/usr/bin/env python3
"""Run an UNCHANGED eval script (fast_mc.py or fulleval7b.py) on an expanded / delta checkpoint.

usage: run_expanded.py fastmc|fulleval <script.py> --ckpt <X> [the script's own args...]
  <X> = a normal .pt                          -> the script's own lm_eval17.build_direct, unchanged
  <X> = a .json "virtual checkpoint"          -> {"spec": SPEC_D | null, "delta": path | null, "src": x24q path,
                                                  "full_bf16": path | null}
        spec given: x24q expanded in memory (expand_x24q.standard_sd), delta = trained tensors of train_text13_expand.py
        full_bf16: a plain {"model": sd} checkpoint with its own "cfg" (the control run's bf16 export)
Only lm_eval17.build_direct is replaced (same body: bf16 weights, fp32 norms/router/bias); requests, scoring,
tokenisation and the fused engine are the scripts' own. fastmc mode first loads the fused engine exactly as fast_mc.py does
so that lm_eval17 binds the same EpodeForCausalLM."""
import importlib.util, json, os, runpy, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
mode, script = sys.argv[1], sys.argv[2]
sys.argv = [script] + sys.argv[3:]
if mode == 'fulleval':   # the patched fused engine (engine/modeling_epode.py) for every model, x24q included
    sys.path.insert(0, '/opt/keyframe-v12-20261106')
    sp = importlib.util.spec_from_file_location('modeling_epode', os.path.join(os.environ.get('FASTMC_ENGINE', '/opt/ev/fused'), 'modeling_epode.py'))
    me = importlib.util.module_from_spec(sp); sys.modules['modeling_epode'] = me; sp.loader.exec_module(me)
# fast_mc loads the engine itself (FASTMC_ENGINE) right before `from lm_eval17 import build_direct`; patch lm_eval17 when it is
# first imported, so it binds whatever engine the script loaded (one module object: its isinstance checks keep working)
import importlib.abc


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != 'lm_eval17':
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(m):
            run(m)
            import expand_eval_build as B
            B.install(m)
        spec.loader.exec_module = exec_module
        return spec


sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17')
sys.meta_path.insert(0, _Hook())
runpy.run_path(script, run_name='__main__')
