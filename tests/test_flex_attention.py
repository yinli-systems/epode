"""FlexAttention fallback (attn_flex41.run_flex) against per-document SDPA (attn_sdpa41.run_sdpa) on packed documents:
local window and global layers, GQA, and a second document layout built after the first one is freed (the caching
allocator usually reuses the address; a block-mask cache keyed by data_ptr returned the old mask, fixed 2026-11-21)."""
from dataclasses import dataclass
import pytest
torch = pytest.importorskip('torch')
if not torch.cuda.is_available():
    pytest.skip('needs a CUDA GPU', allow_module_level=True)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'small_models', 'pretraining'))
import attn_flex41, attn_sdpa41


@dataclass
class Mask:
    cu: torch.Tensor
    max_seq: int
    window: int


def layout(rows, t, seed):
    g = torch.Generator().manual_seed(seed); cu = [0]
    for r in range(rows):
        s = r * t
        while s < (r + 1) * t:
            s = min(s + int(torch.randint(40, 900, (1,), generator=g)), (r + 1) * t); cu.append(s)
    return torch.tensor(cu, device='cuda', dtype=torch.int32)


@pytest.mark.parametrize('window', [256, 0])
def test_flex_matches_sdpa_across_layouts(window):
    torch.manual_seed(0)
    rows, t, H, Hkv, D = 2, 2048, 8, 2, 64
    T = rows * t
    q = torch.randn(T, H, D, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(T, Hkv, D, device='cuda', dtype=torch.bfloat16); v = torch.randn_like(k)
    for seed in (1, 2, 3):                    # each layout is freed before the next one is built
        cu = layout(rows, t, seed)
        m = Mask(cu, int((cu[1:] - cu[:-1]).max()), window)
        err = (attn_flex41.run_flex(q, k, v, m).float() - attn_sdpa41.run_sdpa(q, k, v, m).float()).abs().max().item()
        assert err < 0.05, (seed, err)
        del cu, m
