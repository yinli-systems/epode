import sys, collections
from huggingface_hub import HfApi
api = HfApi()
n = sys.argv[1]; depth = int(sys.argv[2]) if len(sys.argv) > 2 else 2
i = api.dataset_info(n, files_metadata=True)
d = collections.defaultdict(lambda: [0, 0])
for s in i.siblings:
    k = "/".join(s.rfilename.split("/")[:depth])
    d[k][0] += 1; d[k][1] += s.size or 0
print(n, i.sha, i.card_data.get("license") if i.card_data else None)
for k, (c, b) in sorted(d.items()):
    print("%-60s files=%4d GB=%.2f" % (k, c, b/1e9))
