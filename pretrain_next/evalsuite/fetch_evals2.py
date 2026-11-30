#!/usr/bin/env python3
"""fetch_evals2.py - second batch of eval sets. Tries several candidate repos per set.
Writes /opt/evalsuite/raw/<name>/...; prints OK/FAIL per set."""
import fnmatch, sys
from huggingface_hub import HfApi, hf_hub_download
OUT = "/opt/evalsuite/raw"
C = {
    "simpleqa_verified": [("google/simpleqa-verified", ["*.csv", "*.parquet", "*.jsonl", "data/*"])],
    "gsm1k": [("ScaleAI/gsm1k", ["*"]), ("gsm1k/gsm1k", ["*"])],
    "bbeh": [("BBEH/bbeh", ["*"]), ("google/bbeh", ["*"]), ("hails/bbeh", ["*"])],
    "global_mmlu": [("CohereLabs/Global-MMLU", ["en/test-*", "zh/test-*", "ja/test-*", "ko/test-*", "fr/test-*", "de/test-*", "es/test-*", "ar/test-*", "ru/test-*", "hi/test-*"]),
                    ("CohereForAI/Global-MMLU", ["en/test-*", "zh/test-*", "ja/test-*", "fr/test-*", "de/test-*", "es/test-*", "ar/test-*"])],
    "multiloko": [("facebook/multiloko", ["*"]), ("facebook/MultiLoKo", ["*"])],
    "bigcodebench_full": [("bigcode/bigcodebench", ["data/v0.1.4-*"])],
}


def main():
    api = HfApi()
    for name, cands in C.items():
        if len(sys.argv) > 1 and name not in sys.argv[1:]: continue
        done = False; err = ""
        for repo, pats in cands:
            for rev in (None, "refs/convert/parquet"):
                try:
                    files = api.list_repo_files(repo, repo_type="dataset", revision=rev)
                except Exception as e:
                    err = f"{repo}: {type(e).__name__}"; continue
                sel = [f for f in files if any(fnmatch.fnmatch(f, p) for p in pats) and not f.endswith((".md", ".gitattributes", ".py"))]
                if not sel: err = f"{repo}: no files"; continue
                for f in sel[:400]:
                    hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=f"{OUT}/{name}/{repo.replace('/', '__')}")
                print("OK", name, repo, len(sel), flush=True); done = True; break
            if done: break
        if not done: print("FAIL", name, err, flush=True)


if __name__ == "__main__":
    main()
