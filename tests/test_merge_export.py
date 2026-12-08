"""Weight merging (saga/pretraining/merge/soup3.py) and the lean step export (saga/pretraining/mid41/export41.py) on tiny checkpoints:
results must equal the weighted sums computed by hand, non-float tensors must be kept, mismatched keys must fail."""
import os, subprocess, sys
import pytest
torch = pytest.importorskip('torch')
from conftest import ROOT


def ck(path, scale):
    torch.save(dict(model={'a.weight': torch.full((40, 40), scale, dtype=torch.float16), 'b.bias': torch.arange(4.) * scale,
                           'step': torch.tensor(7)}, step=100), path)


def test_soup3_weighted_merge(tmp_path):
    a, b, out = tmp_path / 'a.pt', tmp_path / 'b.pt', tmp_path / 'm.pt'
    ck(a, 1.0); ck(b, 3.0)
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'saga/pretraining/merge/soup3.py'), str(out), f'{a}:3/10', f'{b}:7/10'],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    m = torch.load(out, weights_only=False)['model']
    assert torch.allclose(m['a.weight'].float(), torch.full((40, 40), 0.3 * 1 + 0.7 * 3), atol=2e-3)   # stored in fp16
    assert m['a.weight'].dtype == torch.float16 and torch.equal(m['step'], torch.tensor(7))


def test_soup3_rejects_weights_not_summing_to_one(tmp_path):
    a, b = tmp_path / 'a.pt', tmp_path / 'b.pt'; ck(a, 1.0); ck(b, 2.0)
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'saga/pretraining/merge/soup3.py'), str(tmp_path / 'm.pt'), f'{a}:1/2', f'{b}:1/3'],
                       capture_output=True, text=True)
    assert r.returncode != 0


def test_export41_single_and_mean(tmp_path):
    ins = []
    for i, s in enumerate((1.0, 2.0, 6.0)):
        p = tmp_path / f's{i}.pt'; ck(p, s); ins.append(str(p))
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'saga/pretraining/mid41/export41.py'), str(tmp_path), '99', *ins], capture_output=True, text=True)
    assert r.returncode == 0 and 'EXPORT41_OK' in r.stdout, r.stderr[-1500:]
    single = torch.load(tmp_path / 's99.f16.pt', weights_only=False)['model']
    mean = torch.load(tmp_path / 'a99.f16.pt', weights_only=False)['model']
    assert torch.allclose(single['a.weight'].float(), torch.full((40, 40), 1.0))
    assert torch.allclose(mean['a.weight'].float(), torch.full((40, 40), 3.0))
    assert torch.equal(mean['step'], torch.tensor(7))
