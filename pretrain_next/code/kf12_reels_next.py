"""Domain-weighted uint16 token reels. Writer side lives in build_reels_next.py; this is the trainer's reader.
pretrain_next copy of kf12_reels.py: the only change is that the saved state records the row length and load_state
rescales positions when a later phase trains at another sequence length.

Layout: ROOT/<domain>/<part>.u16, documents each led by EOT (and, from build_reels_next, the part ends with EOT, so
the last document of every part is closed too), documents never split across parts.
Rows are seq+1 contiguous tokens; the attention mask isolates documents at every EOT.
"""
import glob
import os

import numpy as np
import torch

DTYPE, EXT = np.uint16, 'u16'      # E06 (cl100k) reels: set to np.uint32, 'u32' before building MixedReels


def parse_mix(spec):
    mix = {}
    for item in filter(None, spec.split(',')):
        name, value = item.split('=')
        weight = float(value)
        if not np.isfinite(weight) or weight < 0:
            raise ValueError('Invalid mixture weight: ' + item)
        if weight:
            mix[name.strip()] = weight
    if not mix:
        raise ValueError('Empty text mixture')
    return mix


class Domain:
    def __init__(self, root, name, row):
        self.name, self.row = name, row
        self.files = sorted(glob.glob(f'{root}/{name}/*.{EXT}'))
        sizes = [os.path.getsize(f) // np.dtype(DTYPE).itemsize for f in self.files]
        keep = [(f, n // row) for f, n in zip(self.files, sizes) if n >= row]
        if not keep:
            raise ValueError(f'Domain {name} has no complete row under {root}')
        self.files = [f for f, _ in keep]
        self.ends = np.cumsum([n for _, n in keep])
        self.rows = int(self.ends[-1])
        self.maps = {}

    def read(self, index):
        part = int(np.searchsorted(self.ends, index, side='right'))
        local = index - (int(self.ends[part - 1]) if part else 0)
        if part not in self.maps:
            self.maps[part] = np.memmap(self.files[part], dtype=DTYPE, mode='r')
        return self.maps[part][local * self.row:(local + 1) * self.row]


class MixedReels:
    """Each domain walks its own permutation, so a domain repeats only after it is exhausted."""
    def __init__(self, root, mix, seq, seed):
        self.mix = parse_mix(mix) if isinstance(mix, str) else mix
        self.seed, self.row = seed, seq + 1
        self.domains = [Domain(root, name, self.row) for name in self.mix]
        weights = np.asarray([self.mix[d.name] for d in self.domains], dtype=float)
        self.p = weights / weights.sum()
        self.position = {d.name: 0 for d in self.domains}
        self.rng = np.random.default_rng(seed)
        self.orders = {}
        self.files = [f for d in self.domains for f in d.files]
        self.tokens = sum(d.rows for d in self.domains) * self.row

    def order(self, domain, epoch):
        key = domain.name
        if key not in self.orders or self.orders[key][0] != epoch:
            self.orders[key] = (epoch, np.random.default_rng([self.seed, epoch, len(key), sum(map(ord, key))]).permutation(domain.rows))
        return self.orders[key][1]

    def next(self, batch):
        out = np.empty((batch, self.row), dtype=np.int64)
        picks = self.rng.choice(len(self.domains), size=batch, p=self.p)
        for i, pick in enumerate(picks):
            domain = self.domains[pick]
            epoch, offset = divmod(self.position[domain.name], domain.rows)
            out[i] = domain.read(int(self.order(domain, epoch)[offset]))
            self.position[domain.name] += 1
        return torch.from_numpy(out).pin_memory() if torch.cuda.is_available() else torch.from_numpy(out)

    def epochs(self):
        return {d.name: round(self.position[d.name] / d.rows, 4) for d in self.domains}

    def state(self):
        return dict(position=dict(self.position), rng=self.rng.bit_generator.state, row=self.row)

    def load_state(self, state):
        # pretrain_next: a phase may change the sequence length (8k stable/mid -> 16k anneal). Positions count rows, so
        # rescale them by the old/new row length; otherwise a longer row re-reads (or skips) part of every domain.
        old_row = (state or {}).get('row') or self.row
        for name, value in (state or {}).get('position', {}).items():
            if name in self.position:              # a later stage may add or drop domains
                self.position[name] = int(value) * int(old_row) // self.row
        if (state or {}).get('rng'):
            self.rng.bit_generator.state = state['rng']
