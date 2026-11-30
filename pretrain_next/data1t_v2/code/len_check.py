"""len_check.py SHARD N : e5 score at max_len 512 vs 256 on N docs of a norm shard (same head); Spearman and top-30% overlap."""
import sys, io, json, itertools, pickle, numpy as np, torch, zstandard as zstd
from transformers import AutoTokenizer, AutoModel
from scipy.stats import spearmanr
p, n = sys.argv[1], int(sys.argv[2]); view = lambda t: t[:1500] + ("\n" + t[-400:] if len(t) > 1900 else "")
tx = ["passage: " + view(json.loads(l)["text"]) for l in itertools.islice(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(open(p, "rb")), encoding="utf-8"), n)]
tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-base"); m = AutoModel.from_pretrained("intfloat/multilingual-e5-base", dtype=torch.bfloat16).cuda().eval()
mlp = pickle.load(open("/opt/fd1t/emb/head_e5b.pkl", "rb")); key = int(sys.argv[3]) if len(sys.argv) > 3 else 0
def sc(L):
    out = []
    with torch.no_grad():
        for i in range(0, len(tx), 512):
            b = tok(tx[i:i + 512], truncation=True, max_length=L, padding=True, return_tensors="pt").to("cuda")
            h = m(**b).last_hidden_state; k = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = torch.nn.functional.normalize(((h * k).sum(1) / k.sum(1)).float(), dim=-1).cpu().numpy()
            oh = np.zeros((len(e), 4), np.float32); oh[:, key] = 1; out.append(mlp.predict(np.concatenate([e, oh], 1)))
    return np.concatenate(out)
a, b = sc(512), sc(256); ta = a >= np.quantile(a, 0.7); tb = b >= np.quantile(b, 0.7)
print(json.dumps(dict(n=len(a), spearman=float(spearmanr(a, b).correlation), top30_overlap=float((ta & tb).sum() / ta.sum()))))
