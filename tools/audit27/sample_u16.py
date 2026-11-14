# 30 random whole documents of a built domain (both worker halves), decoded, as jsonl
import glob, json, random, sys
import numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'); rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
docs = []
for f in sorted(glob.glob(sys.argv[1])):
    a = np.fromfile(f, dtype=np.uint16); z = np.flatnonzero(a == 0)
    docs += [a[z[i] + 1:z[i + 1]] for i in range(len(z) - 1) if z[i + 1] > z[i] + 1]
for d in rng.sample(docs, min(int(sys.argv[2]), len(docs))):
    print(json.dumps(dict(text=tok.decode(d.tolist())), ensure_ascii=False))
