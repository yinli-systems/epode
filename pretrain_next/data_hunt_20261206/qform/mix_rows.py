"""mix_rows.py A_ROWS B_ROWS OUT_DIR N: interleave N rows from each of two proxy row files (4097 tokens/row) -> OUT_DIR/rows.u16 + CARD.json.
12-06: QF2RC = qform v2 + Dolmino wiki_to_rcqa (yes/no-balanced templates, RCQA3) 50/50, to test RCQA with balanced yes/no items."""
import sys, os, json, numpy as np
a, b, o, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); S = 4097; os.makedirs(o, exist_ok=True)
A = np.fromfile(a, dtype=np.uint16).reshape(-1, S); B = np.fromfile(b, dtype=np.uint16).reshape(-1, S); n = min(n, len(A), len(B))
M = np.empty((2 * n, S), dtype=np.uint16); M[0::2] = A[:n]; M[1::2] = B[:n]; M.tofile(f"{o}/rows.u16")
json.dump(dict(a=a, b=b, rows_each=n, rows=2 * n), open(f"{o}/CARD.json", "w")); print("MIX_ROWS_DONE", 2 * n)
