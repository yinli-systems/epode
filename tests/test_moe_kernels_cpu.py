"""The Triton MoE and attention-prep kernels of hf/modeling_epode.py against the torch reference paths, on a tiny random
model, on the CPU (TRITON_INTERPRET=1). Wraps hf/check_fused_cpu.py, which prints CPU_CHECK OK or FAIL."""
import os, subprocess, sys
import pytest
from conftest import ROOT

pytest.importorskip('triton')


def test_fused_moe_and_attention_prep_match_torch():
    env = dict(os.environ, TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='')
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'hf', 'check_fused_cpu.py'), os.path.join(ROOT, 'hf')],
                       capture_output=True, text=True, env=env, timeout=1800)
    assert r.returncode == 0, r.stderr[-2000:]
    assert 'CPU_CHECK OK' in r.stdout, r.stdout[-2000:]
