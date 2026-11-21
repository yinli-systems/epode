# Attention switch for evaluation on GPUs without FA4 (2026-11-21). With KF_ATTN=flex (or sdpa) on the PYTHONPATH, every
# process that later imports keyframe_extreme_backend gets the FlexAttention (or per-document SDPA) implementation of
# run_fa4; nothing in eval_kf12.py / lm_eval17.py / fulleval7b.py changes. Unset KF_ATTN = FA4 as before.
import os, sys

if os.environ.get('KF_ATTN') in ('flex', 'sdpa'):
    import importlib.abc, importlib.machinery

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != 'keyframe_extreme_backend':
                return None
            sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            orig = spec.loader.exec_module

            def exec_module(module):
                orig(module)
                if os.environ['KF_ATTN'] == 'flex':
                    import attn_flex41
                    module.run_fa4 = attn_flex41.run_flex
                else:
                    import attn_sdpa41
                    module.run_fa4 = attn_sdpa41.run_sdpa
                print(f"KF_ATTN={os.environ['KF_ATTN']}: run_fa4 replaced", file=sys.stderr, flush=True)
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Hook())
