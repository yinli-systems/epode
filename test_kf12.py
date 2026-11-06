"""CPU tests for v12. Run: PYTHONPATH=<v12>:<kfv3> python test_kf12.py <tokenizer.json>"""
import json, os, sys, tempfile
from types import SimpleNamespace
import numpy as np, torch
from PIL import Image
import kf12_model as KF
from kf12_reels import MixedReels, parse_mix
import keyframe_train_take5_v4 as K

ok = lambda name: print('PASS', name)
c = K.Cfg()
for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kf12_cfg.json'))).items():
    setattr(c, k, v)
rep = KF.parameter_report(c); print(json.dumps(rep))
assert 450e6 < rep['total'] < 510e6, rep
with torch.device('meta'):
    m = KF.Model12(c)
assert m.head.weight is m.emb.weight
n = sum(p.numel() for p in m.parameters())
extra = sum(p.numel() for b in m.blocks for name, p in b.named_parameters() if p.dim() < 2 or name.endswith('router'))
assert n - extra - c.d == rep['language'], (n, extra, rep['language'])   # c.d: the final RMSNorm; ok('tied parameter count matches report')

for size, budget in (((512, 512), 144), ((1000, 3000), 576), ((5000, 40), 144), ((10, 10), 144), ((768, 768), 576)):
    r, q = KF.plan_grid(*size, budget); assert 1 <= r * q <= budget and r <= 64 and q <= 64, (size, r, q)
assert KF.plan_grid(768, 768, 576) == (24, 24); ok('grid budgets')

im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 500, 3), dtype=np.uint8))
p, r, q = KF.patchify(im, 144); assert p.shape == (r * q * 4, 768) and p.dtype == np.uint8
vit = KF.NativeViT(64, width=48, depth=1, heads=4).eval()
a = np.asarray(im.resize((q * 32, r * 32), Image.Resampling.BICUBIC))
ref = vit.patch(torch.from_numpy(a).permute(2, 0, 1)[None].float() * (2 / 255) - 1)[0]     # [W, 2r, 2q]
lin = torch.nn.functional.linear(torch.from_numpy(p).float() * (2 / 255) - 1, vit.patch.weight.flatten(1), vit.patch.bias)
g = lin.view(r, q, 2, 2, -1).permute(4, 0, 2, 1, 3).reshape(-1, 2 * r, 2 * q)
assert torch.allclose(ref, g, atol=1e-4); ok('patch order equals Conv2d on the image')

xy = KF.patch_coordinates([(r, q)], 'cpu').view(r, q, 2, 2, 2)
assert xy[0, 0, 0, 0, 0] < xy[0, 0, 0, 1, 0] and xy[0, 0, 0, 0, 1] < xy[0, 0, 1, 0, 1] and xy.abs().max() < 1; ok('patch coordinates')
with torch.no_grad():
    out = vit(torch.from_numpy(np.concatenate([p, p])), torch.tensor([[r, q], [r, q]]))
assert out.shape == (2 * r * q, 64) and torch.allclose(out[:r * q], out[r * q:], atol=1e-5); ok('images are isolated segments')

with tempfile.TemporaryDirectory() as t:
    for d, n in (('a', 5000), ('b', 3000)):
        os.makedirs(f'{t}/{d}'); np.arange(n, dtype=np.uint16).tofile(f'{t}/{d}/0.u16')
    rd = MixedReels(t, 'a=.5,b=.5', 99, 1)
    x = rd.next(8); assert x.shape == (8, 100) and x.dtype == torch.int64
    st = json.loads(json.dumps(rd.state()['position'])); s = rd.state(); y = rd.next(4)
    rd2 = MixedReels(t, 'a=.5,b=.5', 99, 1); rd2.load_state(s); assert torch.equal(rd2.next(4), y); ok('reels resume exactly')
    rows = set()
    r3 = MixedReels(t, 'a=1', 99, 2)
    for _ in range(50): rows.add(int(r3.next(1)[0, 0]))
    assert len(rows) == 50; ok('one epoch visits every row once')
assert parse_mix('a=1,b=0') == {'a': 1.0}

if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
    tok = KF.load_tokenizer(sys.argv[1]); text = '中文 test 12345 def f(x):\n    return x\n'
    enc = tok.encode(text, add_special_tokens=False)
    assert tok.decode(enc.ids, skip_special_tokens=False) == text
    digits = tok.encode('12345', add_special_tokens=False).ids; assert len(digits) == 5
    ok('tokenizer round trip, ids and single digits')
print('ALL PASSED')

import types
rows = np.array([[KF.EOT, 5, 6, KF.EOT, 7, KF.EOT, KF.EOT, KF.EOT]])
m, _ = KF.masks_from_cpu(rows, types.SimpleNamespace(window=4), device='cpu')
assert m.cu.tolist() == [0, 3, 5, 8] and m.max_seq == 3, m.cu.tolist()
print('PASS padding run is one segment')
