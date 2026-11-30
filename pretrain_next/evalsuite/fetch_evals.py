#!/usr/bin/env python3
"""fetch_evals.py - download the evaluation sets of the pretraining eval suite ( 2026-11-30) to /opt/evalsuite/raw/<name>/.
Uses huggingface_hub only (the venv's `datasets` is broken): tries the repo's own files for the split, then the auto-converted
parquet branch refs/convert/parquet. Prints one line per set: OK name n_files | FAIL name reason.
usage: fetch_evals.py [name ...]     (no names = all)
"""
import fnmatch, json, os, sys
from huggingface_hub import HfApi, hf_hub_download

OUT = "/opt/evalsuite/raw"
# name: (repo, [glob patterns on the main branch], [glob patterns on refs/convert/parquet])
S = {
    # --- A. commonsense / reasoning
    "hellaswag": ("Rowan/hellaswag", ["data/validation-*"], ["default/validation/*"]),
    "arc_challenge": ("allenai/ai2_arc", ["ARC-Challenge/test-*"], ["ARC-Challenge/test/*"]),
    "arc_easy": ("allenai/ai2_arc", ["ARC-Easy/test-*"], ["ARC-Easy/test/*"]),
    "piqa": ("ybisk/piqa", ["*valid*"], ["plain_text/validation/*"]),
    "winogrande": ("allenai/winogrande", ["winogrande_xl/validation-*"], ["winogrande_xl/validation/*"]),
    "boolq": ("google/boolq", ["data/validation-*"], ["default/validation/*"]),
    "openbookqa": ("allenai/openbookqa", ["main/test-*"], ["main/test/*"]),
    "sciq": ("allenai/sciq", ["data/test-*", "test-*"], ["default/test/*"]),
    "commonsense_qa": ("tau/commonsense_qa", ["data/validation-*"], ["default/validation/*"]),
    "social_iqa": ("allenai/social_i_qa", ["*validation*"], ["default/validation/*"]),
    "copa": ("aps/super_glue", ["copa/validation-*"], ["copa/validation/*"]),
    "logiqa": ("lucasmccabe/logiqa", ["*test*"], ["default/test/*"]),
    "bbh": ("lukaemon/bbh", ["*/test-*"], ["*/test/*"]),
    "agieval_en": ("hails/agieval-lsat-ar", ["data/test-*"], ["default/test/*"]),   # plus the other agieval-* repos (see AGI below)
    # --- B. knowledge
    "mmlu": ("cais/mmlu", ["all/test-*"], ["all/test/*"]),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", ["data/test-*"], ["default/test/*"]),
    "mmlu_redux": ("edinburgh-dawg/mmlu-redux-2.0", ["*/test-*"], ["*/test/*"]),
    "mmlu_cf": ("microsoft/MMLU-CF", ["val*", "*/val*"], ["*/val/*"]),
    "gpqa_diamond": ("Idavidrein/gpqa", ["gpqa_diamond.csv"], ["gpqa_diamond/train/*"]),
    "supergpqa": ("m-a-p/SuperGPQA", ["*.jsonl", "data/*"], ["default/train/*"]),
    "triviaqa": ("mandarjoshi/trivia_qa", ["rc.nocontext/validation-*"], ["rc.nocontext/validation/*"]),
    "nq_open": ("google-research-datasets/nq_open", ["nq_open/validation-*"], ["nq_open/validation/*"]),
    "truthfulqa_mc": ("truthfulqa/truthful_qa", ["multiple_choice/validation-*"], ["multiple_choice/validation/*"]),
    "medqa": ("GBaker/MedQA-USMLE-4-options", ["*test*"], ["default/test/*"]),
    "simpleqa": ("basicv8vc/SimpleQA", ["*test*", "*.csv"], ["default/test/*"]),
    # --- C. math
    "gsm8k": ("openai/gsm8k", ["main/test-*"], ["main/test/*"]),
    "gsm_symbolic": ("apple/GSM-Symbolic", ["main/test*", "p1/test*", "p2/test*", "*.jsonl"], ["main/test/*", "p1/test/*", "p2/test/*"]),
    "math": ("EleutherAI/hendrycks_math", ["*/test-*"], ["*/test/*"]),
    "math500": ("HuggingFaceH4/MATH-500", ["test.jsonl"], ["default/test/*"]),
    "mathqa": ("allenai/math_qa", ["*test*"], ["default/test/*"]),
    "svamp": ("ChilleD/SVAMP", ["*test*"], ["default/test/*"]),
    "mgsm": ("juletxara/mgsm", ["*/test*", "*.tsv"], ["en/test/*", "zh/test/*"]),
    "aime2024": ("HuggingFaceH4/aime_2024", ["*train*", "data/*"], ["default/train/*"]),
    "aime2025": ("opencompass/AIME2025", ["*"], ["*/test/*"]),
    "amc23": ("math-ai/amc23", ["*test*", "*.jsonl"], ["default/test/*"]),
    # --- D. code
    "humaneval": ("openai/openai_humaneval", ["openai_humaneval/test-*"], ["openai_humaneval/test/*"]),
    "humanevalplus": ("evalplus/humanevalplus", ["data/test-*", "*"], ["default/test/*"]),
    "mbpp": ("google-research-datasets/mbpp", ["full/test-*", "sanitized/test-*"], ["full/test/*", "sanitized/test/*"]),
    "mbppplus": ("evalplus/mbppplus", ["data/test-*", "*"], ["default/test/*"]),
    "cruxeval": ("cruxeval-org/cruxeval", ["data/test-*", "*"], ["default/test/*"]),
    "multipl_e": ("nuprl/MultiPL-E", ["humaneval-cpp/*", "humaneval-java/*", "humaneval-js/*", "humaneval-go/*", "humaneval-rs/*", "humaneval-sh/*"], ["humaneval-cpp/test/*", "humaneval-java/test/*", "humaneval-js/test/*"]),
    "livecodebench": ("livecodebench/code_generation_lite", ["test6.jsonl", "test5.jsonl"], []),
    "bigcodebench": ("bigcode/bigcodebench", ["data/v0.1.4-*"], ["default/v0.1.4/*"]),
    # --- E. English understanding
    "race": ("ehovy/race", ["high/test-*", "middle/test-*"], ["high/test/*", "middle/test/*"]),
    "drop": ("ucinlp/drop", ["data/validation-*"], ["default/validation/*"]),
    "coqa": ("stanfordnlp/coqa", ["data/validation-*"], ["default/validation/*"]),
    "squad_v2": ("rajpurkar/squad_v2", ["squad_v2/validation-*"], ["squad_v2/validation/*"]),
    "rte": ("aps/super_glue", ["rte/validation-*"], ["rte/validation/*"]),
    "anli": ("facebook/anli", ["plain_text/test_r*"], ["plain_text/test_r1/*", "plain_text/test_r2/*", "plain_text/test_r3/*"]),
    "wic": ("aps/super_glue", ["wic/validation-*"], ["wic/validation/*"]),
    "lambada": ("EleutherAI/lambada_openai", ["en/test-*", "default/test-*"], ["en/test/*"]),
    "belebele": ("facebook/belebele", ["data/eng_Latn.jsonl", "data/zho_Hans.jsonl", "eng_Latn/*", "zho_Hans/*"], ["eng_Latn/test/*", "zho_Hans/test/*"]),
    # --- F. Chinese
    "cmmlu": ("haonan-li/cmmlu", ["cmmlu_v1_0_1.zip", "*/test-*", "test/*"], ["*/test/*"]),
    "ceval": ("ceval/ceval-exam", ["*/val-*"], ["*/val/*"]),
    "c3": ("dataset-org/c3", ["*test*"], ["dialog/test/*", "mixed/test/*"]),
    "cmrc2018": ("hfl/cmrc2018", ["*validation*", "*dev*"], ["default/validation/*"]),
    "chid": ("thu-coai/chid", ["*"], ["*/validation/*"]),
    "cluewsc": ("clue/clue", ["cluewsc2020/validation-*"], ["cluewsc2020/validation/*"]),
    "ocnli": ("clue/clue", ["ocnli/validation-*"], ["ocnli/validation/*"]),
    "afqmc": ("clue/clue", ["afqmc/validation-*"], ["afqmc/validation/*"]),
    "chinese_simpleqa": ("OpenStellarTeam/Chinese-SimpleQA", ["*"], ["default/train/*"]),
    # --- G. language modelling held-out
    "wikitext103": ("Salesforce/wikitext", ["wikitext-103-raw-v1/test-*"], ["wikitext-103-raw-v1/test/*"]),
    "paloma": ("allenai/paloma", ["*/test/*", "*/val/*"], []),
}
AGI = ["hails/agieval-lsat-ar", "hails/agieval-lsat-lr", "hails/agieval-lsat-rc", "hails/agieval-logiqa-en", "hails/agieval-sat-math",
       "hails/agieval-sat-en", "hails/agieval-aqua-rat", "hails/agieval-gaokao-chinese", "hails/agieval-gaokao-english", "hails/agieval-logiqa-zh",
       "hails/agieval-jec-qa-kd", "hails/agieval-math"]


def grab(name, repo, pats, conv):
    api = HfApi(); got = []
    for rev, pp in ((None, pats), ("refs/convert/parquet", conv)):
        if not pp: continue
        try:
            files = api.list_repo_files(repo, repo_type="dataset", revision=rev)
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:120]}"; continue
        sel = [f for f in files if any(fnmatch.fnmatch(f, p) for p in pp) and not f.endswith((".md", ".gitattributes", ".py"))]
        if not sel: last = f"no files match on {rev or 'main'}"; continue
        for f in sel:
            p = hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir=f"{OUT}/{name}/{(rev or 'main').replace('/', '_')}")
            got.append(p)
        return got, ""
    return [], last


def main():
    names = sys.argv[1:] or list(S) + ["agieval"]
    os.makedirs(OUT, exist_ok=True); report = {}
    for n in names:
        if n == "agieval":
            tot = 0
            for repo in AGI:
                fs, err = grab("agieval/" + repo.split("-", 1)[1], repo, ["data/test-*", "*test*"], ["default/test/*"]); tot += len(fs)
            print(("OK" if tot else "FAIL"), "agieval", tot, flush=True); report[n] = tot; continue
        repo, pats, conv = S[n]
        try:
            fs, err = grab(n, repo, pats, conv)
        except Exception as e:
            fs, err = [], f"{type(e).__name__}: {str(e)[:150]}"
        print(("OK " if fs else "FAIL ") + n + " " + (str(len(fs)) if fs else err), flush=True); report[n] = len(fs) if fs else err
    json.dump(report, open(f"{OUT}/FETCH_REPORT.json", "w"), indent=1)


if __name__ == "__main__":
    main()
