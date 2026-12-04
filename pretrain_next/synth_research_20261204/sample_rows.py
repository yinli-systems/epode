#!/usr/bin/env python3
"""sample_rows.py OUT_DIR [N_PER_CONFIG] (local Mac, network only; 2026-12-04 22:10 Dubai
Pulls random rows of each candidate synthetic-data config through the public
HF datasets-server /rows API (no dataset files are downloaded): 12 random offsets x 100 rows, spread over the whole split.
Output: OUT_DIR/<name>.jsonl, one {name, sub, text, src, meta} per row. FinePhrase: text = rollout_results[0].text (the generated
document), src = the FineWeb-Edu source document."""
import ast, json, os, random, sys, time, urllib.parse, urllib.request
O = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 1200; os.makedirs(O, exist_ok=True); rnd = random.Random(1204)
API = "https://datasets-server.huggingface.co/rows?"
C = [("fp_faq", "HuggingFaceFW/finephrase", "faq"), ("fp_math", "HuggingFaceFW/finephrase", "math"),
     ("fp_table", "HuggingFaceFW/finephrase", "table"), ("fp_tutorial", "HuggingFaceFW/finephrase", "tutorial"),
     ("nv12_factseek", "nvidia/Nemotron-Pretraining-Specialized-v1.2", "Nemotron-Pretraining-Fact-Seeking"),
     ("nv12_mcq", "nvidia/Nemotron-Pretraining-Specialized-v1.2", "Nemotron-Pretraining-Multiple-Choice"),
     ("nv12_genqa", "nvidia/Nemotron-Pretraining-Specialized-v1.2", "Nemotron-Pretraining-Generative"),
     ("nv1_wikirewrite", "nvidia/Nemotron-Pretraining-Specialized-v1", "Nemotron-Pretraining-Wiki-Rewrite"),
     ("nv1_mathtextbook", "nvidia/Nemotron-Pretraining-Specialized-v1", "Nemotron-Pretraining-Math-Textbooks"),
     ("nv1_rqa", "nvidia/Nemotron-Pretraining-Specialized-v1", "Nemotron-Pretraining-RQA"),
     ("nv1_infinibyte", "nvidia/Nemotron-Pretraining-Specialized-v1", "Nemotron-Pretraining-InfiniByte-Reasoning"),
     ("nv1_stemsft", "nvidia/Nemotron-Pretraining-Specialized-v1", "Nemotron-Pretraining-STEM-SFT"),
     ("nv11_mcq", "nvidia/Nemotron-Pretraining-Specialized-v1.1", "Nemotron-Pretraining-Multiple-Choice"),
     ("nv11_logic", "nvidia/Nemotron-Pretraining-Specialized-v1.1", "Nemotron-Pretraining-Formal-Logic"),
     ("nv11_econ", "nvidia/Nemotron-Pretraining-Specialized-v1.1", "Nemotron-Pretraining-Economics"),
     ("nv11_codeconcepts", "nvidia/Nemotron-Pretraining-Specialized-v1.1", "Nemotron-Pretraining-Code-Concepts")]
only = os.environ.get("ONLY", "").split(",") if os.environ.get("ONLY") else None


def get(ds, cfg, off, ln):
    q = urllib.parse.urlencode(dict(dataset=ds, config=cfg, split="train", offset=off, length=ln))
    for t in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(API + q, headers={"User-Agent": "synth-research-sampler"}), timeout=60) as r:
                return json.load(r)
        except Exception as e:
            err = e; time.sleep(3 + 5 * t)
    raise err


for name, ds, cfg in C:
    if only and name not in only: continue
    out = f"{O}/{name}.jsonl"
    if os.path.exists(out) and sum(1 for _ in open(out)) >= N * 0.9: print("have", name, flush=True); continue
    try:
        tot = get(ds, cfg, 0, 1)["num_rows_total"]
    except Exception as e:
        print("FAIL size", name, repr(e)[:200], flush=True); continue
    offs = sorted(rnd.randrange(0, max(1, tot - 100)) for _ in range((N + 99) // 100)); rows = []
    for off in offs:
        try:
            d = get(ds, cfg, off, 100)
        except Exception as e:
            print("FAIL rows", name, off, repr(e)[:160], flush=True); continue
        for x in d["rows"]:
            r = x["row"]
            if "rollout_results" in r:
                rr = r["rollout_results"]
                rr = ast.literal_eval(rr) if isinstance(rr, str) else rr
                g = rr[0] if rr else {}
                rows.append(dict(name=name, sub=cfg, text=g.get("text") or "", src=r.get("text"),
                                 meta=dict(finish=g.get("finish_reason"), ctok=(g.get("usage") or {}).get("completion_tokens"),
                                           score=r.get("score"), url=r.get("url"))))
            else:
                m = r.get("metadata"); m = ast.literal_eval(m) if isinstance(m, str) and m.startswith("{") else m
                rows.append(dict(name=name, sub=cfg, text=r.get("text") or "", src=None, meta=dict(license=r.get("license"), m=m)))
        time.sleep(0.5)
    with open(out, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("SAMPLED", name, len(rows), "of", tot, flush=True)
