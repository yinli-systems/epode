#!/usr/bin/env python3
"""Download CMMLU + C-Eval (valid) into the eval dataset cache by loading lm-eval 0.4.13's own task definitions
(so the exact dataset revisions lm-eval uses are cached). Caches on /opt only."""
import time, traceback
from lm_eval.tasks import TaskManager
tm = TaskManager()
for g in ['cmmlu', 'ceval-valid']:
    t0 = time.time()
    try:
        d = tm.load_task_or_group([g])
        n = 0
        def walk(x):
            global n
            for k, v in x.items():
                if isinstance(v, dict): walk(v)
                elif v is not None: n += 1
        walk(d)
        print('DL_OK', g, 'subtasks', n, round(time.time() - t0), 's', flush=True)
    except Exception as e:
        print('DL_FAIL', g, type(e).__name__, str(e)[:300], flush=True); traceback.print_exc()
print('DL_DONE')
