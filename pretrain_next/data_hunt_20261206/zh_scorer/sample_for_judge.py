"""sample_for_judge.py (flagship): 40k zh docs for Qwen3-8B labelling, by source token share (cci4 50%, ufw 28%, cci3 17%, fwedu 4%, skypile 1%),
plus a disjoint 4k held-out set. Out: /opt/tmp/zh_judge/{train40k,holdout4k}.jsonl (id, src, text[:3000])."""
import io, json, glob, random, zstandard, os
os.makedirs("/opt/tmp/zh_judge", exist_ok=True)
SH = {"cci4_zh_high": 0.50, "ultrafineweb_zh": 0.28, "cci3_hq": 0.17, "fwedu_zh_v21_45": 0.04, "skypile_zh": 0.01}
N = 44000; out = []
for src, sh in SH.items():
    fs = sorted(glob.glob(f"/opt/fd1t/clean/zh/{src}/*.jsonl.zst")); r = random.Random("judge" + src); r.shuffle(fs); need = int(N * sh); got = []
    per = max(20, need // max(1, min(len(fs), 200)) + 1)
    for f in fs[:200]:
        with open(f, "rb") as fh:
            rd = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"); L = []
            for i, l in enumerate(rd):
                if i >= 3000: break
                L.append(l)
        r.shuffle(L)
        for l in L[:per]:
            t = json.loads(l).get("text", "")
            if len(t) >= 200: got.append(dict(id=f"{src}:{os.path.basename(f)}:{len(got)}", src=src, text=t[:3000]))
        if len(got) >= need: break
    out += got[:need]; print(src, len(got[:need]), flush=True)
random.Random(7).shuffle(out)
with open("/opt/tmp/zh_judge/holdout4k.jsonl", "w") as f:
    for d in out[:4000]: f.write(json.dumps(d, ensure_ascii=False) + "\n")
with open("/opt/tmp/zh_judge/train40k.jsonl", "w") as f:
    for d in out[4000:]: f.write(json.dumps(d, ensure_ascii=False) + "\n")
print("SAMPLE_DONE", len(out))
