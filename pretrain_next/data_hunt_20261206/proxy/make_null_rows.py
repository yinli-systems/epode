#!/usr/bin/env python3
"""make_null_rows.py (EVAL pod; 2026-12-06 08:45 Dubai): null-control replacement rows for proxy arm A2 = base s1 rows that arm A never
used (same permutation as proxy_train.py: RandomState(7) over all base rows, A uses the first 3051*96). Written in the K4/RCQA row layout
(rows of SEQ tokens + 1 trailing token) so proxy_train.py can read them as SYN_ROWS. If BoolQ flips here too, BoolQ is a coin flip at 90M."""
import numpy as np
SEQ = 1024; P = "/opt/flag_eval/data_hunt"
base = np.memmap(f"{P}/proxy_s1/train_base.u16", dtype=np.uint16, mode="r"); nb = (len(base) - 1) // SEQ
order = np.random.RandomState(7).permutation(nb); unused = order[3051 * 96:][:20000]
out = np.concatenate([np.asarray(base[j * SEQ:(j + 1) * SEQ]) for j in unused] + [np.zeros(1, np.uint16)])
out.tofile(f"{P}/NULL/rows.u16"); print("NULL_ROWS", len(unused), len(out))
