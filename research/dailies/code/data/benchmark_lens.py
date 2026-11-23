"""benchmark_lens: builds the evaluation-contamination index for Keyframe data (13-gram hashes of benchmark test/dev text).

Text is normalized (NFKC, lowercase, non-alphanumerics -> space); Latin words and individual CJK characters are tokens.
Run with PYTHONHASHSEED=0 (the filter workers use the same seed so hash() values match)."""
import os, re, sys, json, pickle, unicodedata, collections
assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0"
from datasets import load_dataset

N = 13
TOK = re.compile(r"[㐀-䶿一-鿿豈-﫿]|[^\W_]+", re.UNICODE)


def tokens(s):
    return TOK.findall(unicodedata.normalize("NFKC", s).lower())


def informative(g):
    # numeric runs and highly repetitive windows (test-case inputs, tables) are not evidence of leakage
    return sum(t.isdigit() for t in g) < 6 and len(set(g)) >= 7


def ngrams(toks):
    return {hash(" ".join(toks[i:i + N])) for i in range(len(toks) - N + 1) if informative(toks[i:i + N])}


# code benchmarks: index only the problem statement and reference solution, not generated test inputs
FIELDS = {"humaneval": ["prompt", "canonical_solution"], "humanevalplus": ["prompt", "canonical_solution"],
          "mbpp": ["text", "code"], "mbppplus": ["prompt", "code"]}


def flatten(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from flatten(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from flatten(x)


# (name, repo, config, splits)
BENCH = [
    ("mmlu", "cais/mmlu", "all", ["test", "validation", "dev"]),
    ("mmlu_pro", "TIGER-Lab/MMLU-Pro", None, ["test", "validation"]),
    ("gsm8k", "openai/gsm8k", "main", ["test"]),
    ("humaneval", "openai/openai_humaneval", None, ["test"]),
    ("humanevalplus", "evalplus/humanevalplus", None, ["test"]),
    ("mbpp", "google-research-datasets/mbpp", "full", ["test", "validation", "prompt"]),
    ("mbppplus", "evalplus/mbppplus", None, ["test"]),
    ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", ["test", "validation"]),
    ("arc_easy", "allenai/ai2_arc", "ARC-Easy", ["test", "validation"]),
    ("hellaswag", "Rowan/hellaswag", None, ["validation", "test"]),
    ("winogrande", "allenai/winogrande", "winogrande_xl", ["validation"]),
    ("math", "EleutherAI/hendrycks_math", ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"], ["test"]),
    ("math500", "HuggingFaceH4/MATH-500", None, ["test"]),
    ("openbookqa", "allenai/openbookqa", "main", ["test", "validation"]),
    ("boolq", "google/boolq", None, ["validation"]),
    ("piqa", "ybisk/piqa", None, ["validation"]),
    ("gpqa", "Idavidrein/gpqa", "gpqa_main", ["train"]),
    ("mgsm", "juletxara/mgsm", ["en", "zh"], ["test"]),
    ("agieval_en", "lighteval/agi_eval_en", ["aqua_rat", "logiqa-en", "lsat-ar", "lsat-lr", "lsat-rc", "math", "sat-en", "sat-math"], ["test", "validation", "train"]),
    ("musr", "TAUR-Lab/MuSR", None, ["murder_mysteries", "object_placements", "team_allocation"]),
    ("cmmlu", "haonan-li/cmmlu", None, ["test", "dev"]),
    ("ceval", "ceval/ceval-exam", "ALL", ["test", "val", "dev"]),
]

index, per_bench, status = {}, {}, {}
for name, repo, cfgs, splits in BENCH:
    grams, items = set(), 0
    cfg_list = cfgs if isinstance(cfgs, list) else [cfgs]
    if name == "ceval":
        from huggingface_hub import list_repo_files
        cfg_list = sorted({f.split("/")[0] for f in list_repo_files(repo, repo_type="dataset") if "/" in f and not f.startswith(".")})
    errs = []
    for cfg in cfg_list:
        for sp in splits:
            try:
                ds = load_dataset(repo, cfg, split=sp) if cfg else load_dataset(repo, split=sp)
            except Exception as e:
                errs.append(f"{cfg}/{sp}: {type(e).__name__}"); continue
            for row in ds:
                if name in FIELDS:
                    row = {k: row.get(k) for k in FIELDS[name] if row.get(k)}
                t = tokens(" ".join(flatten(row)))
                if len(t) >= N:
                    grams |= ngrams(t); items += 1
    per_bench[name] = grams
    status[name] = dict(repo=repo, items=items, ngrams=len(grams), errors=errs[:5])
    print(name, status[name], flush=True)

# n-grams shared by many benchmarks are templates ("which of the following ..."), not leakage: drop them
cnt = collections.Counter(g for s in per_bench.values() for g in s)
for name, s in per_bench.items():
    for g in s:
        if cnt[g] <= 2:
            index.setdefault(g, name)
out = sys.argv[1]
pickle.dump(index, open(out + ".tmp", "wb")); os.rename(out + ".tmp", out)
json.dump(dict(n=N, total_ngrams=len(index), dropped_template_ngrams=sum(1 for g in cnt if cnt[g] > 2), benchmarks=status),
          open(out.replace(".pkl", ".json"), "w"), indent=1)
print("index ngrams:", len(index))
