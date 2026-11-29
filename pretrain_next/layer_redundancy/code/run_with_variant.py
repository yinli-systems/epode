#!/usr/bin/env python3
"""[layer_redundancy copy of saga_expand20b/code/run_expanded.py] Run an UNCHANGED eval script (fulleval7b.py) on a variant /
compressed checkpoint: only lm_eval17.build_direct is replaced (lr_build.py); requests, scoring, generation are the script's own.
usage: run_with_variant.py <script.py> --ckpt X.variant.json|X.pt [the script's own args...]"""
import importlib.abc, importlib.util, os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, '/opt/keyframe-v12-20261106')
sp = importlib.util.spec_from_file_location('modeling_epode', os.path.join(os.environ.get('FASTMC_ENGINE', '/opt/t18ev/fused'), 'modeling_epode.py'))
me = importlib.util.module_from_spec(sp); sys.modules['modeling_epode'] = me; sp.loader.exec_module(me)


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != 'lm_eval17':
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name); run = spec.loader.exec_module

        def exec_module(m):
            run(m)
            import lr_build
            lr_build.install(m)
        spec.loader.exec_module = exec_module
        return spec


sys.path.insert(0, '/opt/keyframe-v12-20261106/hf17')
sys.meta_path.insert(0, _Hook())
runpy.run_path(script, run_name='__main__')
