"""CPU end-to-end loader check on real shards: placeholder/patch/audio alignment, packing density, rows per second."""
import json, os, sys, time
import numpy as np, torch
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['KF12_TOKENIZER'] = sys.argv[1]
import train_kf12 as T
import kf12_model as KF
roots = sys.argv[2]
weights = dict(x.split('=') for x in sys.argv[3].split(','))
ds = T.OmniRows(roots, 4096, {k: float(v) for k, v in weights.items()}, 7, 0, 1, '', raw_audio=True)
print('categories', ds.cats, {c: len(ds.by_cat[c]) for c in ds.cats})
it = iter(ds)
n, slots, live, img, aud, targets, start = 0, 0, 0, 0, 0, 0, time.time()
for ids, mask, pix, grid, wav, ntok, tiles, lens, cats in it:
    assert ids.shape == (4097,) and mask.shape == (4097,)
    r = grid.view(-1, 2)
    tokens = int((r[:, 0] * r[:, 1]).sum()) if len(r) else 0
    assert int((ids == KF.IMAGE_ID).sum()) == tokens, 'image placeholders'
    assert pix.shape == (tokens * 4, 768) and pix.dtype == torch.uint8, pix.shape
    assert int((ids == KF.AUDIO_ID).sum()) == int(ntok.sum()), 'audio placeholders'
    assert int(lens.sum()) == wav.numel()
    assert int(ids.max()) < 65536
    pad = int(((ids == KF.EOT) & (mask == 0)).sum())
    n += 1; live += 4097 - pad; img += tokens; aud += int(ntok.sum()); targets += int(mask.sum())
    if n >= int(sys.argv[4]):
        break
dt = time.time() - start
print(json.dumps(dict(rows=n, rows_per_s_per_worker=round(n / dt, 2), fill=round(live / (n * 4097), 3), image_share=round(img / (n * 4097), 3),
                      audio_share=round(aud / (n * 4097), 3), target_share=round(targets / (n * 4097), 3))))
print('LOADER PASS')
