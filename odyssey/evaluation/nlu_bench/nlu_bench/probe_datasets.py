# probe/download the classic NLU benchmark datasets into /opt/hf_eval/datasets
import datasets
print("datasets", datasets.__version__, flush=True)
for p, c, s in [("nyu-mll/glue", "rte", "validation"), ("aps/super_glue", "cb", "validation"), ("EleutherAI/drop", None, "validation"),
                ("nyu-mll/blimp", "adjunct_island", "train"), ("ehovy/race", "high", "test"),
                ("clue/clue", "afqmc", "validation"), ("clue/clue", "tnews", "validation"), ("clue/clue", "ocnli", "validation"),
                ("clue/clue", "cmnli", "validation"), ("clue/clue", "cluewsc2020", "validation"), ("clue/clue", "csl", "validation"),
                ("clue/clue", "c3", "validation"), ("clue/clue", "iflytek", "validation")]:
    try:
        d = datasets.load_dataset(p, c, split=s)
        lab = d.features.get("label"); print("OK", p, c, len(d), list(d.features), getattr(lab, "names", None), flush=True)
    except Exception as e:
        print("FAIL", p, c, type(e).__name__, str(e)[:200], flush=True)
