# stream the first N MB of a remote jsonl file, print random docs (head+tail) -- usage: repo file nMB nshow seed head tail
import sys, json, random
from huggingface_hub import HfFileSystem
repo, f, mb, nshow, seed, head, tail = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
fs = HfFileSystem()
with fs.open(f"datasets/{repo}/{f}", "rb") as fh:
    buf = fh.read(mb << 20)
lines = buf.split(b"\n")[:-1]
R = [json.loads(l) for l in lines]
print(f, len(R), "docs from", mb, "MB")
random.seed(seed)
for r in random.sample(R, nshow):
    t = r["text"]; m = r.get("meta") or {}
    print("\n#########", len(t), {k: m.get(k) for k in ("lm_q1q2_score","openwebmath_score","openwebmath_perplexity","arxiv_id","domain","lm_label")}, r.get("url"))
    print(t[:head])
    if len(t) > head + tail: print("\n.....[END].....\n" + t[-tail:])
