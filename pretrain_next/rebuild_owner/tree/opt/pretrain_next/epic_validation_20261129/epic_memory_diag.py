"""REBUILT 2026-11-30 as NEW code (the original source was not in any record; only the call
epic_memory_diag.record(out, step, rank) is known). Read-only CUDA memory diagnostics: appends one JSON line
per call to <out>/memory_diag.rank<R>.jsonl. Touches no tensor used by the maths and never synchronises streams
beyond what torch.cuda.memory_stats itself does (host-side allocator counters)."""
import json, os, time
import torch


def record(out, step, rank):
    if not torch.cuda.is_available():
        return None
    s = torch.cuda.memory_stats()
    row = dict(event='epic_memory_diag', step=int(step), rank=int(rank), t=time.time(),
               allocated_gib=s.get('allocated_bytes.all.current', 0) / 2**30,
               reserved_gib=s.get('reserved_bytes.all.current', 0) / 2**30,
               peak_allocated_gib=s.get('allocated_bytes.all.peak', 0) / 2**30,
               peak_reserved_gib=s.get('reserved_bytes.all.peak', 0) / 2**30,
               alloc_retries=s.get('num_alloc_retries', 0), ooms=s.get('num_ooms', 0))
    try:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, f'memory_diag.rank{rank}.jsonl'), 'a') as f:
            f.write(json.dumps(row) + '\n')
    except OSError:
        pass
    return row
