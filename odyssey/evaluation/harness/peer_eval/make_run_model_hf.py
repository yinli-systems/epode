"""make_run_model_hf.py RUN_MODEL_PY OUT_PY (peer-eval pod; 2026-12-05 19:30 Dubai): writes run_model_hf.py = run_model.py with the
model served by Hugging Face transformers (lm-eval HFLM) instead of vLLM. Groups, tasks, shots, task files, output files and FLAGEVAL lines
are taken unchanged from run_model.py, so the two runners cannot drift apart."""
import sys

src, out = sys.argv[1:3]
L = open(src).read().split("\n")
head = '''#!/usr/bin/env python3
"""run_model_hf.py NAME MODEL_DIR OUT_DIR [GROUPS] [LIMIT].
Generated from run_model.py by make_run_model_hf.py: same groups / tasks / shots / task files / outputs, but the model is served by Hugging
Face transformers (lm-eval HFLM, bf16, trust_remote_code), for the ~15B MoE base models vLLM 0.34 cannot run: MiniCPM5-15B-A2.5B (needs
transformers >= 5.25), Instella-MoE-16B-A3B, AllenAI EMO 1b14b, Ling-mini-2.0 (vLLM's BailingMoeV2 path gave random-level scores),
JetMoE-8B, XVERSE-MoE-A4.2B. Run with /opt/peer_eval/venv_hf (the peer venv with transformers 5.26)."""
import json, os, sys, time
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager'''
i_argv = next(i for i, l in enumerate(L) if l.startswith("name, path, out = sys.argv[1:4]"))
i_t0 = next(i for i, l in enumerate(L) if l.startswith("t0 = time.time()"))
i_tm = next(i for i, l in enumerate(L) if l.startswith("tm = TaskManager("))
model = ('t0 = time.time()\n'
         'lm = HFLM(pretrained=path, dtype="bfloat16", trust_remote_code=True, max_length=4096, batch_size="auto",\n'
         '          max_batch_size=int(os.environ.get("HF_MAXBS", "32")), device="cuda")\n'
         'print("LL_PATH", type(lm).__name__, flush=True)\n'
         'print(f"LOADED {name} in {time.time()-t0:.0f} s", flush=True)')
new = "\n".join([head] + L[i_argv:i_t0] + [model] + L[i_tm:])
open(out, "w").write(new)
print("wrote", out)
