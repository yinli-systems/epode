"""REBUILD 2026-11-30: SkipMixedReels = kf12_reels.MixedReels + skip(batch).
skip() advances the stream exactly like next() (same rng.choice draw, same per-domain positions) but reads and pins nothing,
so a rank can drop the micro-batches owned by the other GPU (KF_SKIP_FOREIGN_MICROS=1) and stay in lockstep."""
import numpy as np
from kf12_reels import MixedReels, parse_mix, Domain   # noqa: F401


class SkipMixedReels(MixedReels):
    def skip(self, batch):
        picks = self.rng.choice(len(self.domains), size=batch, p=self.p)
        for pick in picks:
            self.position[self.domains[pick].name] += 1
