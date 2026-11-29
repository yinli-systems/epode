import sys
from huggingface_hub import HfApi
api = HfApi()
for n in sys.argv[1:]:
    try:
        i = api.dataset_info(n, files_metadata=True)
        files = [(s.rfilename, s.size) for s in i.siblings]
        tot = sum(s or 0 for _, s in files)
        print("==", n, "sha", i.sha[:10], "gated", i.gated, [t for t in (i.tags or []) if t.startswith("license")], "files", len(files), "GB %.1f" % (tot/1e9), flush=True)
        for f, s in files[:60]:
            print("   ", f, s, flush=True)
    except Exception as e:
        print("==", n, "ERR", type(e).__name__, str(e)[:150], flush=True)
