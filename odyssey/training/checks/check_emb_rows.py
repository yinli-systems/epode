#!/usr/bin/env python3
"""Check 5 - the chat rows of a checkpoint's embedding were actually trained (CPU, read-only).

x24q symptom: END (id 9) norm 2.62 = the norm of never-used reserved rows; user/assistant only slightly trained (cos 0.785).
For a pretraining / mid-training / anneal checkpoint of the flagship every template row (EOT 0, user 4, assistant 5,
system 6, END 9) must
  * differ from the init norm: |norm / median(reserved 10..31) - 1| > --min-norm-gap (default 0.10), and
  * not be a pure copy of another row (cos > 0.999 with EOT means "endinit copy, never trained": a post-training init
    fix, not pretraining).
Reads .safetensors with numpy only (bf16/f16/f32) or .pt via torch (state['model'] or a flat state dict).
usage: check_emb_rows.py CKPT [--key emb.base.weight] [--min-norm-gap 0.10]
"""
import argparse, json, struct, sys
import numpy as np

TEMPLATE = {'eot': 0, 'user': 4, 'assistant': 5, 'system': 6, 'end': 9}
RESERVED = range(10, 32)     # <|reserved_1..22|> in tok17/bpe65536_r1: never used by any template or corpus (ids 32+ are byte tokens)
KEYS = ('emb.base.weight', 'emb.weight', 'model.emb.weight', 'model.embed_tokens.weight', 'embed_tokens.weight', 'head.weight', 'lm_head.weight')


def rows_safetensors(path, want_key, ids):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n
        key = want_key or next((k for k in KEYS if k in hdr), None) or next(k for k, v in hdr.items() if k != '__metadata__' and len(v['shape']) == 2 and v['shape'][0] >= 32000)
        meta = hdr[key]; dt = meta['dtype']; V, D = meta['shape']; s, _ = meta['data_offsets']
        size = {'BF16': 2, 'F16': 2, 'F32': 4}[dt]
        out = []
        for i in ids:
            f.seek(base + s + i * D * size); raw = f.read(D * size)
            if dt == 'BF16':
                out.append((np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32))
            else:
                out.append(np.frombuffer(raw, dtype=np.float16 if dt == 'F16' else np.float32).astype(np.float32))
    return key, np.stack(out)


def rows_pt(path, want_key, ids):
    import torch
    sd = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    sd = sd.get('model', sd)
    key = want_key or next(k for k in KEYS if k in sd)
    w = sd[key]
    return key, w[list(ids)].float().numpy()


def analyse(rows, ids, gap):
    R = dict(zip(ids, rows)); res = list(RESERVED)
    ref = float(np.median([np.linalg.norm(R[i]) for i in res]))
    cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
    out, P = dict(reserved_median_norm=round(ref, 4)), []
    for name, i in TEMPLATE.items():
        n = float(np.linalg.norm(R[i])); c = cos(R[i], R[0]) if i else 1.0
        out[name] = dict(id=i, norm=round(n, 4), norm_over_reserved=round(n / ref, 3), cos_with_eot=round(c, 4))
        if abs(n / ref - 1) <= gap: P.append(f'{name} (id {i}) norm {n:.3f} ~ reserved init norm {ref:.3f}: never trained')
        if i and c > 0.999: P.append(f'{name} (id {i}) is a copy of the EOT row (cos {c:.4f}): initialized, not trained')
    out['cos_user_assistant'] = round(cos(R[4], R[5]), 4)
    return out, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('--key', default=''); ap.add_argument('--min-norm-gap', type=float, default=0.10)
    a = ap.parse_args()
    ids = sorted(set(TEMPLATE.values()) | set(RESERVED))
    key, rows = (rows_safetensors if a.ckpt.endswith('.safetensors') else rows_pt)(a.ckpt, a.key, ids)
    out, P = analyse(rows, ids, a.min_norm_gap)
    print(json.dumps(dict(ckpt=a.ckpt, key=key, **out)))
    for p in P: print('PROBLEM', p)
    print('CHECK_EMB_ROWS', 'OK' if not P else 'FAIL', len(P))
    sys.exit(0 if not P else 1)


if __name__ == '__main__':
    main()
