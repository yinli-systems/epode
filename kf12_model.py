"""Keyframe v12: 500M-class native multimodal MoE, built on the existing kernels.

Differences from the 20261105 run, each aimed at a measured problem:
  * own 64K byte-level BPE (single-digit numbers) instead of cl100k: smaller vocabulary layer, better zh/math;
  * tied input/output embedding with sqrt(d) input scale: the vocabulary layer is paid for once;
  * wider and shallower trunk (d=1024, 12 layers) with 32 fine-grained experts: fewer memory-bound passes, lower decode depth;
  * aspect-preserving native-resolution vision (NaFlex style): one ViT pass per image, no overview+tile duplication;
  * router bias balancing is expected to be on (--router-bias-lr), which the 500M run left at 0.

Import this module before anything that copies token ids out of mm_native.
"""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

import keyframe_train_take5_v4 as K
import keyframe_extreme_backend as backend
import mm_native as MM

EOT, IMAGE_ID, AUDIO_ID = 0, 1, 2          # first entries of tok_train.SPECIALS
K.EOT = EOT
MM.EOT, MM.IMAGE_ID, MM.AUDIO_ID = EOT, IMAGE_ID, AUDIO_ID

PATCH, MERGE = 16, 2
CELL = PATCH * MERGE                       # one LM token covers 32x32 pixels
GENERAL_BUDGET, DENSE_BUDGET = 144, 576    # LM tokens per image: ~384^2 and ~768^2 pixels
MAX_ASPECT_CELLS = 64


def masks_from_cpu(rows, c, device='cuda'):
    """Document segments for FA4. A run of EOT padding is one segment: counted singly it made thousands of 1-token documents."""
    rows = np.asarray(rows)
    b, t = rows.shape
    boundaries = []
    for i in range(b):
        e = np.flatnonzero(rows[i] == EOT)
        e = e[np.concatenate(([True], e[1:] != e[:-1] + 1))] if len(e) else e
        starts = np.unique(np.concatenate(([0], e)))
        boundaries.extend((i * t + starts).tolist())
    boundaries.append(b * t)
    offsets = np.asarray(boundaries, dtype=np.int32)
    cu = torch.tensor(offsets, device=device, dtype=torch.int32)
    max_seq = int(np.diff(offsets).max())
    return backend.VarlenMask(cu, max_seq, c.window), backend.VarlenMask(cu, max_seq, 0)


backend.masks_from_cpu = masks_from_cpu


def load_tokenizer(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(path)
    for name, want in (('<|eot|>', EOT), ('<|image|>', IMAGE_ID), ('<|audio|>', AUDIO_ID)):
        if tok.token_to_id(name) != want:
            raise ValueError(f'{name} must be id {want}')
    return tok


def plan_grid(width, height, budget):
    """(rows, cols) of LM tokens: preserves aspect, never exceeds budget, never upscales beyond 2x."""
    if width < 1 or height < 1 or budget < 1:
        raise ValueError('Invalid image size or budget')
    scale = min(math.sqrt(budget * CELL * CELL / (width * height)), 2.0)
    rows = min(MAX_ASPECT_CELLS, max(1, round(height * scale / CELL)))
    cols = min(MAX_ASPECT_CELLS, max(1, round(width * scale / CELL)))
    while rows * cols > budget:
        if rows >= cols:
            rows -= 1
        else:
            cols -= 1
    return rows, cols


def patchify(image, budget):
    """PIL image -> (uint8 [rows*cols*4, 768], rows, cols).

    The four patches of one LM token are adjacent, so the 2x2 merge is a reshape. Each patch is flattened
    as (channel, y, x), matching the layout of the Conv2d patch embedding it replaces.
    """
    image = image.convert('RGB')
    rows, cols = plan_grid(image.width, image.height, budget)
    a = np.asarray(image.resize((cols * CELL, rows * CELL), Image.Resampling.BICUBIC))
    a = a.reshape(rows, MERGE, PATCH, cols, MERGE, PATCH, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    return np.ascontiguousarray(a).reshape(rows * cols * MERGE * MERGE, 3 * PATCH * PATCH), rows, cols


def patch_coordinates(grids, device):
    """Normalized (x, y) in [-1, 1] of every patch, in patchify order. grids: [n, 2] rows/cols of LM tokens."""
    out = []
    for rows, cols in grids:
        r = torch.arange(rows, device=device).view(rows, 1, 1, 1)
        c = torch.arange(cols, device=device).view(1, cols, 1, 1)
        py = torch.arange(MERGE, device=device).view(1, 1, MERGE, 1)
        px = torch.arange(MERGE, device=device).view(1, 1, 1, MERGE)
        y = ((r * MERGE + py + .5) / (rows * MERGE) * 2 - 1).expand(rows, cols, MERGE, MERGE)
        x = ((c * MERGE + px + .5) / (cols * MERGE) * 2 - 1).expand(rows, cols, MERGE, MERGE)
        out.append(torch.stack((x, y), -1).reshape(-1, 2))
    return torch.cat(out)


class NativeViT(nn.Module):
    """OwnViT's body at native resolution. Parameter names match OwnViT, so its checkpoints load directly.

    Position embeddings are bilinearly sampled from the 32x32 table at each patch's relative coordinate
    (SigLIP2 NaFlex), and every image is a separate varlen attention segment.
    forward(patches uint8 [P,768], grids long [n,2]) -> [sum rows*cols, d_model].
    """
    def __init__(self, d_model, width=768, depth=12, heads=12):
        super().__init__()
        self.patch = nn.Conv2d(3, width, PATCH, PATCH)
        self.pos = nn.Parameter(torch.zeros(1024, width)); nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(MM._Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.proj = nn.Sequential(nn.LayerNorm(4 * width), nn.Linear(4 * width, d_model), nn.GELU(),
                                  nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        self.out_scale = nn.Parameter(torch.ones(()))
        self.width = width

    def forward(self, patches, grids):
        dev = patches.device
        grid_list = [(int(r), int(c)) for r, c in grids.tolist()]
        lengths = [r * c * MERGE * MERGE for r, c in grid_list]
        if sum(lengths) != patches.shape[0]:
            raise ValueError('Patch count does not match image grids')
        x = patches.float().mul_(2 / 255).sub_(1)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            h = F.linear(x, self.patch.weight.flatten(1), self.patch.bias)
            table = self.pos.t().reshape(1, self.width, 32, 32).float()
            coords = patch_coordinates(grid_list, dev).view(1, 1, -1, 2)
            h = h + F.grid_sample(table, coords, mode='bilinear', padding_mode='border', align_corners=False)[0, :, 0].t().to(h.dtype)
            if dev.type == 'cuda':
                cu = torch.tensor(np.cumsum([0] + lengths, dtype=np.int32), device=dev)
                for b in self.blocks:
                    h = b.packed(h, cu, max(lengths))
            else:                                   # CPU tests only
                parts = list(h.split(lengths))
                for b in self.blocks:
                    parts = [b(p[None])[0] for p in parts]
                h = torch.cat(parts)
            h = self.norm(h).reshape(-1, MERGE * MERGE * self.width)
            return self.proj(h.float()) * self.out_scale


def split_vit_params(vt):
    """(projector side, ViT body): the projector connects vision to the language model and keeps a higher LR."""
    head, body = [], []
    for name, p in vt.named_parameters():
        if p.requires_grad:
            (head if name.startswith('proj') or name == 'out_scale' else body).append(p)
    return head, body


def split_saved_vit_group(saved, vt):
    """Rewrite a one-group ViT optimizer state to the (head, ..., body) layout. Adam moments stay with their parameters."""
    names = [n for n, p in vt.named_parameters() if p.requires_grad]
    groups = [dict(g) for g in saved['param_groups']]
    ids = groups[0]['params']
    if len(ids) != len(names):
        raise ValueError('Saved ViT optimizer group does not match the model')
    is_head = [n.startswith('proj') or n == 'out_scale' for n in names]
    groups[0]['params'] = [i for i, h in zip(ids, is_head) if h]
    body = dict(groups[0]); body['params'] = [i for i, h in zip(ids, is_head) if not h]
    return dict(state=saved['state'], param_groups=groups + [body])


def image_prompt(encode, index, total, tokens):
    label = encode(f'Image {index}:\n') if total > 1 else []
    return label + [IMAGE_ID] * tokens + encode('\n')


def audio_prompt(encode, index, total, tokens):
    label = encode(f'Audio {index}:\n') if total > 1 else []
    return label + [AUDIO_ID] * tokens + encode('\n')


class Model12(K.Model):
    """Tied embedding. `head.weight` IS `emb.weight`; the input lookup is scaled by sqrt(d)."""
    def __init__(self, c):
        super().__init__(c)
        self.head.weight = self.emb.weight

    @torch.no_grad()
    def init_weights(self, seed=1234):
        super().init_weights(seed)
        self.emb.weight.mul_(self.c.d ** -.5)       # unit-RMS input after scaling
        # With tied weights and zero-init residual branches, step-0 output is the input embedding, so the logit of
        # "next token = current token" is about sqrt(d) and initial loss lands near 23. A small final gain removes that.
        self.norm.weight.fill_(.1)


class ScaledEmbedding(nn.Module):
    """Scaled token lookup with IMAGE_ID / AUDIO_ID rows replaced, in order, by .visual / .audio."""
    def __init__(self, base, scale):
        super().__init__()
        self.base, self.scale, self.visual, self.audio = base, scale, None, None

    @property
    def weight(self):
        return self.base.weight

    def forward(self, ids):
        x = self.base(ids) * self.scale
        flat = x.reshape(-1, x.shape[-1])
        for token, value in ((IMAGE_ID, self.visual), (AUDIO_ID, self.audio)):
            if value is not None:
                at = torch.nonzero(ids.flatten() == token, as_tuple=True)[0]
                if at.numel() != value.shape[0]:
                    raise ValueError(f'Media placeholder mismatch for token {token}: {at.numel()} vs {value.shape[0]}')
                flat = flat.index_copy(0, at, value.to(x.dtype))
        return flat.view_as(x)


def compile_muon():
    """Newton-Schulz was the largest Python-side cost in the profile; compiling fuses its elementwise work."""
    K.newton_schulz = torch.compile(K.newton_schulz, dynamic=True)


def parameter_report(c, vision=89418241, audio=40681665):
    """Exact trunk arithmetic for a config, used by tests and the launch plan."""
    attention = c.d * 2 * c.n_head * c.head_dim + c.d * 2 * c.n_kv * c.head_dim + c.n_head * c.head_dim * c.d
    expert = 3 * c.d * c.exp_ff
    shared = 3 * c.d * c.shared_ff
    dense = 3 * c.d * c.dense_ff
    n_moe = c.n_layer - c.n_dense
    embedding = c.vocab * c.d
    trunk = c.n_layer * attention + n_moe * (c.n_exp * expert + shared) + c.n_dense * dense
    active = c.n_layer * attention + n_moe * (c.top_k * expert + shared) + c.n_dense * dense
    return dict(embedding=embedding, trunk=trunk, language=embedding + trunk, total=embedding + trunk + vision + audio,
                active_trunk=active, active_with_head=active + embedding, head_flop_share=embedding / (active + embedding))
