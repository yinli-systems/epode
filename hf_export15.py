#!/usr/bin/env python3
"""Stage the 1B MoE for the Hugging Face Hub: BF16 safetensors (no optimizer state), config, tokenizer and model code.

Weights: the final mid-trained model (runs14/mid15 step 2000) at the top level and the end of pretraining (runs14/1b step
24000) in pretrain-24000/. The output head is tied to the embedding, so head.weight is checked equal and not stored; the
loader (code/load_keyframe.py) ties it again. Each file is read back and compared with the checkpoint before upload.
usage: hf_export15.py <stage_dir>
"""
import glob, hashlib, json, os, shutil, sys
import torch
from safetensors.torch import save_file, load_file

R = '/opt/keyframe-v12-20261106'
SRC = [R, '/opt/omni-tide-20261102/source/kfv3', '/opt/omni-tide-20261102/source/ace', '/opt/data14']   # training PYTHONPATH order
CODE = ['kf12_model.py', 'kf12_infer.py', 'eval_kf12.py', 'pt_exec.py', 'moe14.py', 'swiglu14.py', 'train_text13.py',
        'outer_sync.py', 'mix13.py', 'launch_1b14.sh', 'launch_mid15.sh', 'build_web15.py', 'build_hq15.py',
        'build_obqa15.py', 'keyframe_train_take5_v4.py', 'keyframe_extreme_backend.py', 'keyframe_extreme_bench.py',
        'keyframe_eval_kvfast.py', 'mm_native.py', 'video_model_runtime.py']
LOADER = '''"""Load the Keyframe 1B MoE from model.safetensors (BF16). Needs this folder on sys.path, PyTorch >= 2.9, a CUDA GPU.
usage: model, cfg = load_keyframe('path/to/repo')            # or 'path/to/repo/pretrain-24000' for end-of-pretraining
"""
import json, os
import torch
from safetensors.torch import load_file
import keyframe_train_take5_v4 as K
import keyframe_extreme_backend as backend
import kf12_model as KF


def load_keyframe(path, seq=4096):
    backend.configure_performance(True); backend.enable_fa4()    # FlashAttention-4 varlen path, as in training and eval
    root = path if os.path.exists(os.path.join(path, 'config.json')) else os.path.dirname(path)
    c = K.Cfg()
    for k, v in json.load(open(os.path.join(root, 'config.json')))['arch'].items():
        setattr(c, k, v)
    c.seq = seq
    model = KF.Model12(c)
    model.emb = KF.ScaledEmbedding(model.emb, c.d ** .5)
    sd = {k: v.float() for k, v in load_file(os.path.join(path, 'model.safetensors')).items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.head.weight = model.emb.base.weight            # tied output head
    bad = [k for k in missing if k != 'head.weight']
    if bad or unexpected:
        raise RuntimeError(f'weights do not match the model: missing {bad[:4]} unexpected {unexpected[:4]}')
    return model.cuda().eval(), c


@torch.no_grad()
def next_token_logits(model, c, ids):
    """ids: int64 numpy array [batch, seq] (documents separated by end-of-text id 0). Returns float32 logits [batch, seq, vocab]
    with the model's logit soft-cap applied, exactly as in training and evaluation."""
    x = torch.from_numpy(ids).cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = model.hidden(x, backend.masks_from_cpu(ids, c))
        lg = (h @ model.head.weight.bfloat16().t()).float()
    return c.softcap * torch.tanh(lg / c.softcap)
'''


def find(name):
    for d in SRC:
        hit = glob.glob(f'{d}/{name}')
        if hit:
            return hit[0]
    raise SystemExit(f'missing source file {name}')


def export(ckpt, out):
    sd = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)
    m = sd['model']
    assert torch.equal(m['head.weight'], m['emb.base.weight']), 'head is not tied to the embedding'
    w = {k: v.to(torch.bfloat16).contiguous().clone() for k, v in m.items() if k != 'head.weight'}
    os.makedirs(out, exist_ok=True)
    save_file(w, f'{out}/model.safetensors', metadata=dict(format='pt', step=str(sd['step']), source=os.path.relpath(ckpt, R)))
    back = load_file(f'{out}/model.safetensors')
    assert back.keys() == w.keys() and all(torch.equal(back[k], w[k]) for k in w), 'read-back mismatch'
    n = sum(v.numel() for v in w.values())
    print('EXPORTED', out, sd['step'], len(w), 'tensors', round(n / 1e9, 4), 'B params', os.path.getsize(f'{out}/model.safetensors'), flush=True)
    return sd['cfg'], n


def main():
    st = sys.argv[1]
    if os.path.exists(st):
        shutil.rmtree(st)
    cfg, n = export(f'{R}/runs14/mid15/step_0002000.pt', st)
    export(f'{R}/runs14/1b/step_0024000.pt', f'{st}/pretrain-24000')
    json.dump(dict(model_type='keyframe-moe', arch=cfg, params_total=n, params_active_per_token=311_000_000, tied_embeddings=True,
                   eot_token_id=0, dtype='bfloat16'), open(f'{st}/config.json', 'w'), indent=1)
    shutil.copy(f'{st}/config.json', f'{st}/pretrain-24000/config.json')
    shutil.copy(f'{R}/tok/bpe49152.json', f'{st}/tokenizer.json')
    os.makedirs(f'{st}/code', exist_ok=True)
    for f in CODE:
        shutil.copy(find(f), f'{st}/code/{f}')
    shutil.copy(f'{R}/kf14_A_cfg.json', f'{st}/code/kf14_A_cfg.json')
    open(f'{st}/code/load_keyframe.py', 'w').write(LOADER)
    for f in sorted(glob.glob(f'{st}/**/*', recursive=True)):
        if os.path.isfile(f):
            print('FILE', os.path.relpath(f, st), os.path.getsize(f))
    print('STAGE_DONE', flush=True)


if __name__ == '__main__':
    main()
