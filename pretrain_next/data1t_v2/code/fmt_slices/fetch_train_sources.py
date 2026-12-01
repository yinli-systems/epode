#!/usr/bin/env python3
"""fetch_train_sources.py - download TRAIN splits only of the HF datasets used by the fmt_follow / concise_reason slices.
Files whose path names a test / validation / dev split are never downloaded. Output: /opt/fd1t/synth/_src/hf/<name>/ (as published)
+ FETCH_LOG.json (repo, revision sha, files, licence from the card when available). HF_HOME=/opt/hf_home (token never printed).
usage: fetch_train_sources.py [name ...]"""
import json, os, re, sys, time
os.environ["HF_HOME"] = "/opt/hf_home"   # the pod shell exports HF_HOME=/workspace/...: never use it (geesefs)
os.environ.pop("HF_HUB_CACHE", None); os.environ.pop("HUGGINGFACE_HUB_CACHE", None)
from huggingface_hub import HfApi, hf_hub_download

OUT = "/opt/fd1t/synth/_src/hf"
# name -> (repo, path regex that selects the train files)
SRC = {
    "arc": ("allenai/ai2_arc", r"ARC-(Challenge|Easy)/train-.*\.parquet$"),
    "obqa": ("allenai/openbookqa", r"additional/train-.*\.parquet$"),
    "csqa": ("tau/commonsense_qa", r"data/train-.*\.parquet$"),
    "sciq": ("allenai/sciq", r"data/train-.*\.parquet$"),
    "mmlu_aux": ("cais/mmlu", r"auxiliary_train/train-.*\.parquet$"),
    "boolq": ("google/boolq", r"data/train-.*\.parquet$"),
    "squad": ("rajpurkar/squad", r"plain_text/train-.*\.parquet$"),
    "drop": ("ucinlp/drop", r"data/train-.*\.parquet$"),
    "strategyqa": ("ChilleD/StrategyQA", r"(data/)?train.*\.(parquet|json|jsonl)$"),
    "folio": ("tasksource/folio", r"(data/)?(folio[^/]*train|train)[^/]*\.(parquet|jsonl?|csv)$"),
    "logiqa_en": ("lucasmccabe/logiqa", r"(^|/)(train|Train)[^/]*\.(parquet|txt|jsonl?)$"),
    "logiqa_zh": ("jiacheng-ye/logiqa-zh", r"(^|/)train[^/]*\.(parquet|txt|jsonl?|json)$"),
    "cmrc2018": ("hfl/cmrc2018", r"(^|/)(train|cmrc2018_train)[^/]*\.(parquet|json|jsonl)$"),
    "c3": ("dataset-org/c3", r"(mixed|dialog)/train-.*\.parquet$"),
}
BAD = re.compile(r"(?i)(^|[/_\-.])(test|tests|validation|valid|val|dev|eval)([/_\-.]|$)")


def main():
    names = sys.argv[1:] or list(SRC)
    api = HfApi(); log = {}
    lp = f"{OUT}/FETCH_LOG.json"
    if os.path.exists(lp): log = json.load(open(lp))
    for n in names:
        repo, pat = SRC[n]
        try:
            info = api.dataset_info(repo, files_metadata=False)
            files = [s.rfilename for s in info.siblings]
            pick = [f for f in files if re.search(pat, f) and not BAD.search(f)]
            if not pick:
                pq = [f for f in api.list_repo_files(repo, repo_type="dataset", revision="refs/convert/parquet")]
                pick = [("refs/convert/parquet", f) for f in pq if "train" in f and not BAD.search(f) and f.endswith(".parquet")]
            else:
                pick = [(info.sha, f) for f in pick]
            got = []
            for rev, f in pick:
                p = hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=f"{OUT}/{n}")
                got.append(dict(file=f, rev=rev, bytes=os.path.getsize(p)))
            card = (info.card_data or {}) if hasattr(info, "card_data") else {}
            lic = card.get("license") if isinstance(card, dict) else getattr(card, "license", None)
            log[n] = dict(repo=repo, sha=info.sha, license=lic, files=got, gated=getattr(info, "gated", None), t=time.strftime("%F %T"))
            print("OK", n, repo, len(got), sum(x["bytes"] for x in got), lic, flush=True)
            if not got: print("  available files:", files[:40], flush=True)
        except Exception as e:  # noqa
            log[n] = dict(repo=repo, error=f"{type(e).__name__}: {str(e)[:300]}")
            print("FAIL", n, repo, type(e).__name__, str(e)[:200], flush=True)
        json.dump(log, open(lp, "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); main()
