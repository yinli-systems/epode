"""fmt_monitor_eval.py - monitoring evals on the held-out splits of fmt_follow / concise_reason.

  fmt_monitor_eval.py prompts VAL.jsonl OUT_prompts.jsonl
      -> one request per held-out record: {"id", "messages" (all turns before the last assistant turn), "slice", "fam", "budget"}
         (the same request format as /opt/epode_ev2/requests, so the usual generation harness can run it; greedy, max 1024 new tokens)
  fmt_monitor_eval.py score VAL.jsonl GENERATIONS.jsonl
      GENERATIONS: {"id", "output"} per line. Prints, overall and per slice / family / language:
        format_compliance  the output parses under the requested format (strict parser of fmt_parse; answer may be wrong)
        answer_accuracy    parses AND equals the gold
        within_budget      among prompts with an explicit length budget: the budget is respected
        clean_stop         output ends with the requested answer form (nothing after it) and was not cut at the token limit
"""
import collections, json, sys
from fmt_parse import check, budget_check

MISMATCH = ("mc_mismatch", "label_mismatch", "num_mismatch", "math_mismatch", "text_mismatch", "list_mismatch", "code_out_mismatch",
            "json_mismatch", "table_mismatch")
ENDING = ("final_line_pattern", "text_after_boxed", "tag_form", "code_block_form", "untrimmed_or_empty", "not_single_line", "not_single_letter")


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def prompts(val, out):
    with open(out, "w", encoding="utf-8") as f:
        for r in load(val):
            msgs = r["meta"]["messages"]; last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
            f.write(json.dumps(dict(id=r["id"], messages=msgs[:last], slice=r["meta"]["slice"], fam=r["meta"]["fam"],
                                    budget=r["meta"].get("budget")), ensure_ascii=False) + "\n")


def score(val, gens):
    G = {g["id"]: g for g in load(gens)}; agg = collections.defaultdict(collections.Counter)
    for r in load(val):
        g = G.get(r["id"])
        if g is None: continue
        ck = r["meta"]["checks"][-1]; it = dict(ck["gold"]); sp = ck["spec"]
        out = (g.get("output") or "").strip()
        why = check(out, it, sp)
        fmt_ok = why == "" or why in MISMATCH
        b = budget_check(out, sp) if sp.get("budget") not in (None, "brief") else None
        for key in ("all", f"slice={r['meta']['slice']}", f"fam={r['meta']['fam']}", f"lang={r['lang']}"):
            a = agg[key]; a["n"] += 1; a["format_ok"] += fmt_ok; a["correct"] += why == ""
            a["clean_stop"] += why not in ENDING and not g.get("truncated", False)
            if b is not None: a["budget_n"] += 1; a["budget_ok"] += b == ""
            if why: a["why:" + why] += 1
    for key, a in sorted(agg.items()):
        n = a["n"] or 1
        line = f"{key:28s} n={a['n']:5d} format={a['format_ok'] / n:.3f} acc={a['correct'] / n:.3f} clean_stop={a['clean_stop'] / n:.3f}"
        if a["budget_n"]: line += f" within_budget={a['budget_ok'] / a['budget_n']:.3f} (n={a['budget_n']})"
        print(line)


if __name__ == "__main__":
    {"prompts": prompts, "score": score}[sys.argv[1]](*sys.argv[2:])
