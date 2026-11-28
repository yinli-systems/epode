#!/usr/bin/env python3
"""Build records/epode_ev2.jsonl from the Epode-pod ev2 results (copied read-only into raw/epode/).

Inputs (all local copies, see records/epode_ev2_NOTES.md):
  raw/epode/results/<run>/{score,loglik,loglik.partial,p0_score,fastmc,res}.json   (pipeline-computed scores)
  raw/epode/rescored_partial.jsonl   (runs without score.json: completed tasks rescored with ev2 tasks.score, CPU, read-only)
  raw/epode/mix/<mix>/pack/MIX_REPORT.json, raw/epode/pairstats_full.json, raw/epode/jobs/*.sh
Lineage / hyper-parameters are hand-coded below from job scripts, ev2 logs, the 2026-11-27 audit and the session
transcript (job invocations); each row cites them in `source`.
"""
import json, os, re
from pathlib import Path

B = Path("$HOME/Desktop/Epode-Saga7B/bench_gain_predictor")
RAW = B / "raw/epode"
RES = RAW / "results"
OUT = B / "records/epode_ev2.jsonl"
TRANSCRIPT = "local:<MEMORY> (job invocations)"
AUDIT = "local:audit/epode_pod_audit.md;local:audit/epode_pod_registry.json"


def P(x, nd=2):
    return None if x is None else round(100 * x, nd)


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


# --------------------------------------------------------------------------------------------- score extraction
MTC_TYPES = ["are_you_sure", "cancel", "clarify", "correction", "keep_lang", "keep_length", "number_only", "only_date", "second", "shorter"]


def chat_scores(sc, prefix=""):
    """ev2_chat_greedy_v1 score dict (fractions) -> percent metrics."""
    out = {}
    g = lambda t, k: sc.get(t, {}).get(k)
    if "chat_open" in sc:
        c = sc["chat_open"]
        out.update({"stop_rate": P(c.get("natural_stop")), "loop": P(c.get("repetition")), "chat_mean_tokens": round(c["mean_tokens"], 1),
                    "chat_zh_stop": P(c.get("zh_natural_stop")), "chat_en_stop": P(c.get("en_natural_stop")),
                    "chat_zh_loop": P(c.get("zh_repetition")), "chat_en_loop": P(c.get("en_repetition"))})
    if "mtc" in sc:
        m = sc["mtc"]
        out["mtc"] = P(m.get("pass_rate"))
        out["mtc_mean_tokens"] = round(m["mean_tokens"], 1)
        for t in MTC_TYPES:
            if f"type_{t}" in m:
                out[f"mtc_{t}"] = P(m[f"type_{t}"])
        for l in ("en", "zh"):
            if f"lang_{l}" in m:
                out[f"mtc_{l}"] = P(m[f"lang_{l}"])
    if "ifeval" in sc:
        i = sc["ifeval"]
        out.update({"ifeval_ps": P(i.get("prompt_level_strict_acc")), "ifeval_il": P(i.get("inst_level_strict_acc")),
                    "ifeval_pl": P(i.get("prompt_level_loose_acc")), "ifeval_ll": P(i.get("inst_level_loose_acc")),
                    "ifeval_stop": P(i.get("natural_stop")), "ifeval_loop": P(i.get("repetition")),
                    "ifeval_mean_tokens": round(i["mean_tokens"], 1)})
    if "multiif" in sc and "all_avg" in sc["multiif"]:
        m = sc["multiif"]
        out["multiif"] = P(m["all_avg"])
        out["multiif_en"] = P(m.get("English_avg"))
        out["multiif_zh"] = P(m.get("Chinese_avg"))
        for t in (1, 2, 3):
            out[f"multiif_t{t}_ps"] = P(m.get(f"all_t{t}_prompt_strict"))
            out[f"multiif_t{t}_is"] = P(m.get(f"all_t{t}_inst_strict"))
        out["multiif_stop"] = P(m.get("natural_stop"))
    if "gsm8k" in sc and "acc" in sc["gsm8k"]:
        out["gsm8k_chat"] = P(sc["gsm8k"]["acc"]); out["gsm8k_stop"] = P(sc["gsm8k"].get("natural_stop"))
    if "math500" in sc and "acc" in sc["math500"]:
        out["math500"] = P(sc["math500"]["acc"]); out["math500_stop"] = P(sc["math500"].get("natural_stop"))
    if "humanevalplus" in sc and "pass@1_plus" in sc["humanevalplus"]:
        out["humaneval_plus"] = P(sc["humanevalplus"]["pass@1_plus"])
    if "mbppplus" in sc and "pass@1_plus" in sc["mbppplus"]:
        out["mbpp_plus"] = P(sc["mbppplus"]["pass@1_plus"])
    return {prefix + k: v for k, v in out.items() if v is not None}


LL = {"hellaswag": "hellaswag", "arc_challenge": "arc_c", "arc_easy": "arc_e", "piqa": "piqa", "openbookqa": "openbookqa",
      "sciq": "sciq", "winogrande": "winogrande", "boolq": "boolq", "avg8": "avg8", "mmlu_5shot": "mmlu"}


def loglik_scores(d):
    return {LL[k]: P(v) for k, v in d.items() if k in LL}


def fastmc_scores(d):
    out = {"fastmc_avg8": d.get("avg8"), "fastmc_mmlu": d.get("mmlu", {}).get("acc")}
    return {k: v for k, v in out.items() if v is not None}


def p0_scores(d):
    s = d["scores"]; out = {}
    if "multichallenge" in s: out["p0_multichallenge"] = round(s["multichallenge"]["score"], 2)
    if "wildbench" in s:
        out["p0_wildbench"] = round(s["wildbench"]["wb_score"], 2); out["p0_wildbench_mean"] = round(s["wildbench"]["mean"], 3)
        out["p0_wildbench_loop"] = round(s["wildbench"]["repetition"], 2)
    if "alpacaeval" in s:
        out["p0_alpacaeval_lc"] = round(s["alpacaeval"]["lc_win_rate"], 2); out["p0_alpacaeval_wr"] = round(s["alpacaeval"]["win_rate"], 2)
    if "arenahard" in s: out["p0_arenahard"] = round(s["arenahard"]["win_rate"], 2)
    if "mtbench" in s:
        out["mt_bench"] = round(s["mtbench"]["score"], 3); out["mt_bench_t1"] = round(s["mtbench"]["turn1"], 3)
        out["mt_bench_t2"] = round(s["mtbench"]["turn2"], 3)
    if "simpleqa" in s:
        out["p0_simpleqa_correct"] = round(s["simpleqa"]["correct"], 2); out["p0_simpleqa_not_attempted"] = round(s["simpleqa"]["not_attempted"], 2)
    if "followbench" in s:
        out["p0_followbench_en"] = round(s["followbench"]["en_hsr"], 2); out["p0_followbench_zh"] = round(s["followbench"]["zh_hsr"], 2)
    return out


RESCORED = {}
for l in open(RAW / "rescored_partial.jsonl"):
    l = l.strip()
    if l.startswith("{\""):
        for run, res in json.loads(l).items():
            RESCORED[run] = {t: v for t, v in res.items() if "task" in v}

# IFHELD lines (ev2/ifheld.py output in /opt/epode_ev2/logs/*.log): IFEval inst-level strict accuracy by constraint group
# (held_out = 5 types never rewarded by ifrl rounds 1-3; rewarded = ifgen EN/ZH ids; never_generated = rest).
IFHELD = {  # run: (held_out, rewarded, never_generated, log)
    "antirep_note": (57.4, 32.4, 64.5, "ifrl1_note.log"), "ifrl1_note": (60.5, 37.3, 58.1, "ifquick1_note.log (ifrl1_note_ife)"),
    "ifrl2_note": (62.3, 40.4, 58.1, "ifrl2_note.log"), "ifrl3_note": (59.9, 39.9, 54.8, "ifrl3_note.log"),
    "ifrl4_note": (64.8, 42.1, 61.3, "ifrl4_note.log"), "ifrl5_note": (66.0, 41.5, 61.3, "ifrl5_note.log"),
    "ifrl6_note": (63.0, 41.2, 64.5, "ifrl6_note.log"), "ifrl7_note": (76.5, 44.8, 67.7, "ifrl7_note.log"),
    "ifagg_note": (69.8, 43.1, 61.3, "ifagg_note.log"), "ifagg2_note": (73.5, 52.3, 67.7, "ifagg2_note.log"),
    "ifagg3_note": (73.5, 55.2, 67.7, "ifagg3_note.log"), "ifagg4_note": (78.4, 52.9, 67.7, "ifagg4_note.log"),
    "antirep_verse": (69.1, 51.8, 54.8, "ifaggC_verse.log"), "ifrl1_verse": (75.3, 52.9, 58.1, "ifrl1_verse.log"),
    "ifaggA_verse": (75.9, 57.9, 67.7, "ifaggA_verse.log"), "ifaggB_verse": (74.1, 58.0, 61.3, "ifaggB_verse.log"),
    "ifaggC_verse": (75.3, 57.7, 64.5, "ifaggC_verse.log"), "antirep_canto": (76.5, 57.7, 67.7, "ifaggA_canto.log"),
    "ifrl1_canto": (79.0, 62.4, 83.9, "ifrl1_canto.log"), "ifaggA_canto": (82.1, 65.7, 74.2, "ifaggA_canto.log"),
    "pref1s3_saga": (75.3, 66.3, 83.9, "ifrl1_saga.log"), "ifrl1_saga": (83.3, 71.3, 96.8, "ifrl1_saga.log"),
    "ifrl2_saga": (82.7, 71.9, 96.8, "ifrl2_saga.log"),
}

# --------------------------------------------------------------------------------------------- data features
MIX = {}
for f in (RAW / "mix").glob("*/pack/MIX_REPORT.json"):
    MIX[f.parts[-3]] = json.loads(f.read_text())
PAIRS = json.loads((RAW / "pairstats_full.json").read_text())
SFT_CAT = {"chat": "dom_chat", "s1_chat": "dom_chat", "instruction": "dom_if", "s1_instruction": "dom_if", "knowledge": "dom_knowledge",
           "s1_knowledge": "dom_knowledge", "math": "dom_math", "code": "dom_code", "logic": "dom_reasoning", "safety": "dom_safety",
           "reading": "dom_reading", "s1_reading": "dom_reading", "behavior": "dom_behavior", "s1_behavior": "dom_behavior"}
VERIFIED_SRC = ("teacher_ifverified_v1", "teacher_chat_verified_v1", "teacher_exam_train_v1", "teacher_think_verified_v1")


def sft_data(mix, override=None):
    t = MIX[mix]["train"]; s = t["stats"]; L = s["loss_tokens"]
    d = {}
    for k, v in t["loss_tokens_by_category"].items():
        key = SFT_CAT.get(k, "dom_" + k)
        d[key] = round(d.get(key, 0) + v / L, 3)
    src = t.get("loss_tokens_by_source", {})
    d["zh_share"] = round(t["loss_tokens_by_language"].get("zh", 0) / L, 3)
    d["verified"] = round(sum(v for k, v in src.items() if k.startswith(VERIFIED_SRC)) / L, 3)
    d["rows"] = t["convs"]; d["tokens"] = s["tokens"]; d["loss_tokens"] = L; d["packed_rows"] = s["rows"]
    d["reply_len"] = round(L / s["assistant_end_tokens"], 1)
    d["later_turn_loss_share"] = round(s["later_turn_loss_tokens"] / L, 3)
    d["on_policy"] = 0
    d["top_sources"] = {k: round(v / L, 3) for k, v in sorted(src.items(), key=lambda x: -x[1])[:6]}
    if override:
        d.update(override)
    return d


BEHAV = {"no_stop", "repetition", "soft_repetition", "ramble", "copy", "empty", "chosen_repetitive_skip"}


def pair_data(files, extra=None):
    """Aggregate pair stats over the files that make up one training set (pairs counted, not deduplicated)."""
    n = 0; ch = rj = lg = zh = mt = 0.0; dom = {}
    for f in files:
        s = PAIRS[f]; k = s["n"]; n += k
        ch += s["chosen_tok"] * k; rj += s["rejected_tok"] * k; lg += s["chosen_longer"] * k; zh += s["zh_share"] * k; mt += s["multiturn_share"] * k
        for kind, c in s["kinds"].items():
            b, _, sub = kind.partition(":")
            sub = sub or b
            if b in ("ifrl", "ifrl_rescue", "cons") or kind == "constraint":
                key = "dom_if"
            elif b == "multi":
                key = "dom_multiturn"
            elif b == "replay":
                key = "dom_math" if sub == "wrong_answer" else "dom_code" if "code" in sub else "dom_behavior"
            elif kind == "wrong_answer":
                key = "dom_knowledge"
            elif b.startswith("quality") or b in ("brevity", "long"):
                key = "dom_chat"
            elif b == "rep" or sub in BEHAV or kind in BEHAV:
                key = "dom_behavior"
            else:
                key = "dom_other"
            dom[key] = dom.get(key, 0) + c
    d = {k: round(v / n, 3) for k, v in sorted(dom.items())}
    own = sum(c for f in files for k, c in PAIRS[f]["kinds"].items() if k.startswith("ifrl:"))
    resc = sum(c for f in files for k, c in PAIRS[f]["kinds"].items() if k.startswith("ifrl_rescue:"))
    # verified = share of pairs whose chosen reply passed a program check (IFEval checker / maths answer / unit test /
    # verified exam answer): constraint, ifrl*, replay maths/code, MC knowledge, lapo multi-turn constraint pairs
    ver = sum(d.get(k, 0) for k in ("dom_if", "dom_knowledge", "dom_math", "dom_code", "dom_multiturn"))
    d.update(rows=n, reply_len=round(ch / n, 1), rejected_len=round(rj / n, 1), chosen_longer_share=round(lg / n, 3),
             zh_share=round(zh / n, 3), multiturn_pair_share=round(mt / n, 3), verified=round(ver, 3))
    if own or resc:
        d.update(chosen_on_policy_share=round(own / n, 3), teacher_rescue_share=round(resc / n, 3))
    if extra:
        d.update(extra)
    return d


# --------------------------------------------------------------------------------------------- lineage / hp table
FAM = {"note": "note0.5b", "verse": "verse1.1b", "canto": "canto3.3b", "saga": "saga7b"}
APO = dict(lr=5e-6, beta=0.1, loss="apo_zero", epochs=2)
SFT_LOG = "epode:/opt/epode_ev2/logs/{}"
R = {}  # run -> dict(stage, parent, merge_parents, data, hp, notes, src)


def add(run, **kw):
    R[run] = kw


# bases / refs
for m in ("note", "verse", "canto", "saga"):
    add(f"{m}_base", stage="base", parent=None, notes={
        "note": "Note-0.5B-Base (0.49B MoE, 0.17B active); END/role chat rows untrained -> no natural stop (stop 24%, loop 87%).",
        "verse": "Verse-1.1B-Base (1.12B MoE); END row untrained (stop 10%, loop 86%).",
        "canto": "Canto-3.3B-Base (HF rev 4cc1e85); im_end never trained. ev2 chat eval was SIGTERMed: only chat_open/mtc/ifeval responses complete, rescored locally.",
        "saga": "Saga 7B x24q base (6.93B MoE), release layout saga_base_hf; END id9 untrained. fastmc_* = old pod-M fast_mc harness (results/saga_base_fastmc/res.json)."}[m],
        src=AUDIT)

# ---- Note SFT
add("s1_note_lr2e-5", stage="sft", parent="note_base", data=("s1_note", None),
    hp=dict(lr=2e-5, emb_lr=6.7e-6, steps=473, tokens=30.0e6, seq_len=4096, loss="sft", epochs=1.05, rows_per_step=24),
    notes="S1 behaviour warm-up WITHOUT END/role init and emb_lr=lr/3: END never learned -> stop 6%, loop 91%.", src="job_s1.sh;s1_note_2e-5.log")
for lr, steps in (("2e-5", 473), ("5e-5", 473)):
    add(f"s1_note_ei_lr{lr}", stage="sft", parent="note_base", data=("s1_note", None),
        hp=dict(lr=float(lr), emb_lr=float(lr), steps=steps, tokens=30.0e6, seq_len=4096, loss="sft", epochs=1.05, rows_per_step=24),
        notes="S1 from note_endinit (END row := EOT row). Eval SIGTERMed: only chat_open/mtc/ifeval(/multiif) complete, rescored locally.",
        src=f"job_s1b.sh;s1_note_ei_{lr}.log")
add("s1_note_ri_lr5e-5", stage="sft", parent="note_base", data=("s1_note", None),
    hp=dict(lr=5e-5, emb_lr=5e-5, steps=946, tokens=60.0e6, seq_len=4096, loss="sft", epochs=2.1, rows_per_step=24),
    notes="S1 from note_roleinit (END<-EOT + role rows 4/5/6 <- word means), 2 epochs. Chosen S1 for Note.", src="job_s1c.sh;s1_note_ri_5e-5_2ep.log")
add("s2_note_lr3e-5", stage="sft", parent="s1_note_ri_lr5e-5", data=("s2_note", dict(teacher="Qwen3-1.7B (non-thinking) distill1; rest original pool answers (tag q>=4)", code_style="mixed", math_style="mixed", judge_selected=0)),
    hp=dict(lr=3e-5, emb_lr=3e-5, steps=2564, tokens=160.0e6, seq_len=4096, loss="sft", epochs=1.39, rows_per_step=24),
    notes="S2 multi-skill distillation (chat/instr/reading/knowledge from Qwen3-1.7B teacher; math/code/logic original verified-source answers).", src="job_s2.sh;select_stage2.py;s2_note_3e-5.log")
add("s3_note_lr2e-5", stage="sft", parent="s2_note_lr3e-5",
    data=("s3_note", dict(rows=136660, tokens=47085328, loss_tokens=24571836, packed_rows=11530, reply_len=138.7, later_turn_loss_share=0.28,
                          select_shares={"ifv": .40, "kn": .25, "beh": .15, "s2_replay": .20}, replay_share=0.2, teacher="Qwen3-30B-A3B-Instruct-2507 (ifgen/kngen verified) + S2 replay")),
    hp=dict(lr=2e-5, emb_lr=2e-5, steps=587, tokens=30.0e6, seq_len=4096, loss="sft", epochs=1.22, rows_per_step=24),
    notes="S3 targeted repair: verified IF + exam-train knowledge + behaviour + S2 replay. rows/tokens from the run log; category/zh shares from the CURRENT MIX_REPORT, which was re-packed later (12,841 vs 11,530 packed rows) -> approximate.",
    src="job_s3.sh;select_stage3.py;s3_note.log")
add("s3b_note_lr2e-5", stage="sft", parent="s2_note_lr3e-5",
    data=("s3b_note", dict(select_shares={"ifv": .30, "kn": .25, "beh": .30, "s2_replay": .15}, replay_share=0.15, teacher="Qwen3-30B-A3B-Instruct-2507 (ifgen/kngen verified) + S2 replay")),
    hp=dict(lr=2e-5, emb_lr=2e-5, steps=560, tokens=30.0e6, seq_len=4096, loss="sft", epochs=1.04, rows_per_step=24),
    notes="S3 variant: S3_SHARE ifv .30/kn .25/beh .30/s2 .15, S3_MAX_IF_TURNS=2; loglik killed.", src="job_s3b.sh;s3b_note.log;local:d745cce9 transcript (S3_SHARE)")
add("s4_note_lr2e-5", stage="sft", parent="apo_note_apo_note_s3_note_lr2e-5",
    data=("s4_note", dict(teacher="Qwen3-30B-A3B-Instruct-2507 (rgen chat: concise verified maths, KodCode unit-tested code)", code_style="chat_explained", math_style="concise", replay_share=0.49)),
    hp=dict(lr=2e-5, emb_lr=2e-5, steps=235, tokens=16.0e6, seq_len=4096, loss="sft", epochs=0.98, rows_per_step=24),
    notes="S4 maths/code repair SFT after the 2 APO rounds (select_canto_s3: mathcode .40 / s2 .35 / beh .12 / ifv .13). No loglik.", src="job_s4.sh;select_canto_s3.py;rgen.py;s4_note.log")
# ---- Verse SFT
add("s1_verse_ei_lr1.5e-5", stage="sft", parent="verse_base", data=("s1_verse", None),
    hp=dict(lr=1.5e-5, emb_lr=1.5e-5, steps=817, tokens=50.0e6, seq_len=4096, loss="sft", epochs=1.27, rows_per_step=24),
    notes="S1 from verse_endinit. Eval SIGTERMed: only chat_open/mtc/ifeval complete, rescored locally.", src="job_s1b.sh;s1_verse_ei_1.5e-5.log")
add("s1_verse_ri_lr3e-5", stage="sft", parent="verse_base", data=("s1_verse", None),
    hp=dict(lr=3e-5, emb_lr=3e-5, steps=1634, tokens=100.0e6, seq_len=4096, loss="sft", epochs=2.53, rows_per_step=24),
    notes="S1 from verse_roleinit, 100M loss tokens (~2.5 epochs). Chosen S1 for Verse.", src="job_s1c.sh;s1_verse_ri_3e-5_2ep.log")
add("s2_verse_lr2e-5", stage="sft", parent="s1_verse_ri_lr3e-5", data=("s2_verse", dict(teacher="Qwen3-1.7B (non-thinking) distill1; rest original pool answers", code_style="mixed", math_style="mixed", judge_selected=0)),
    hp=dict(lr=2e-5, emb_lr=2e-5, steps=4608, tokens=300.0e6, seq_len=4096, loss="sft", epochs=1.88, rows_per_step=24),
    notes="S2 multi-skill distillation.", src="job_s2.sh;select_stage2.py;s2_verse_2e-5.log")
add("s3_verse_lr1.5e-5", stage="sft", parent="s2_verse_lr2e-5", data=("s3_verse", dict(replay_share=0.27, teacher="Qwen3-30B-A3B-Instruct-2507 (ifgen/kngen verified) + S2 replay")),
    hp=dict(lr=1.5e-5, emb_lr=1.5e-5, steps=1272, tokens=70.0e6, seq_len=4096, loss="sft", epochs=1.41, rows_per_step=24),
    notes="S3 targeted repair (ifv/kn/beh/s2 replay).", src="job_s3.sh;s3_verse.log")
add("s4_verse_lr1e-5", stage="sft", parent="apo_verse_apo_verse_s3_verse_lr1.5e-5",
    data=("s4_verse", dict(teacher="Qwen3-30B-A3B-Instruct-2507 (rgen chat)", code_style="chat_explained", math_style="concise", replay_share=0.51)),
    hp=dict(lr=1e-5, emb_lr=1e-5, steps=288, tokens=20.0e6, seq_len=4096, loss="sft", epochs=1.05, rows_per_step=24),
    notes="S4 maths/code repair; crashed at final save (disk full), exported from step 288/290. Worse than parent on IF/maths/code.", src="job_s4.sh;s4_verse.log;s4_verse_fin.log")
# ---- Canto SFT
add("s1_canto_ri_lr2e-5", stage="sft", parent="canto_base", data=("s1_canto", None),
    hp=dict(lr=2e-5, emb_lr=2e-5, steps=480, tokens=60.0e6, seq_len=4096, loss="sft", epochs=1.33, rows_per_step=48),
    notes="S1 = s1_verse source mix re-packed for cl100k, from canto_base_ri (im_end<-EOT, im_start<-role mean). loglik killed.", src="job_canto_s1.sh;s1_canto.log")
add("s2_canto_lr1.5e-5", stage="sft", parent="s1_canto_ri_lr2e-5",
    data=("s2_canto", dict(teacher="Qwen3-30B-A3B-Instruct-2507 (distill3) judge-filtered + verified ifgen/kngen/behaviour + judged pool answers", judge_selected=1, code_style="mixed", math_style="mixed")),
    hp=dict(lr=1.5e-5, emb_lr=1.5e-5, steps=1609, tokens=200.1e6, seq_len=4096, loss="sft", epochs=0.98, rows_per_step=48),
    notes="S2 Canto mix (select_canto.py). NB the job script says --loss-tokens 125M but the run log has 1609 steps = 200M loss tokens (log used). loglik killed.",
    src="job_canto_s2.sh;select_canto.py;s2_canto.log")
add("s3_canto_lr1e-5", stage="sft", parent="s2_canto_lr1.5e-5",
    data=("s3_canto", dict(teacher="Qwen3-30B-A3B-Instruct-2507 (rgen chat concise maths + KodCode code, verified)", code_style="chat_explained", math_style="concise", replay_share=0.46)),
    hp=dict(lr=1e-5, emb_lr=1e-5, steps=297, tokens=40.0e6, seq_len=4096, loss="sft", epochs=1.14, rows_per_step=48),
    notes="S3 maths/code repair (mathcode 6.2M / s2 replay 14M / beh 4.8M / ifv 5.2M loss tokens).", src="job_canto_s3.sh;select_canto_s3.py;s3_canto.log")
add("reason_canto_lr1e-5", stage="sft", parent="s3_canto_lr1e-5",
    data=("reason_canto", dict(teacher="Qwen3-30B-A3B-Thinking-2507 (verified long reasoning) + 25% chat replay", math_style="long_latex", code_style="chat_explained", replay_share=0.25)),
    hp=dict(lr=1e-5, emb_lr=1e-5, steps=159, tokens=25.1e6, seq_len=4096, loss="sft", epochs=2.2, rows_per_step=48),
    notes="Reasoning SFT (8,021 think rows: 6,455 maths / 1,566 code). Eval = reasoning protocol (min_new 3584, scored after </think>), only GSM8K finished (rescored locally): 27.5% hit the budget. Audit: init verified = s3_canto (job comment says S2).",
    src="job_canto_reason.sh;reason_canto.log;reason_canto.sel.json;" + AUDIT, suite="epode_ev2_reason")
# ---- Saga SFT
add("s1_saga_ri_lr2e-5", stage="sft", parent="saga_base", data=("s1_saga", None),
    hp=dict(lr=2e-5, emb_lr=2e-5, steps=491, tokens=60.0e6, seq_len=4096, loss="sft", epochs=1.59, rows_per_step=48),
    notes="Saga S1 = Canto S1 recipe (s1_verse source mix re-packed for bpe65536), from saga_base_ri (END<-EOT, roles<-word means).", src="job_saga_s1.sh;s1_saga.log")
add("s2_saga_lr1.5e-5", stage="sft", parent="s1_saga_ri_lr2e-5",
    data=("s2_saga", dict(teacher="Qwen3-30B-A3B-Instruct-2507 (distill3) judge-filtered + verified pools (= s2_canto source mix)", judge_selected=1, code_style="mixed", math_style="mixed")),
    hp=dict(lr=1.5e-5, emb_lr=1.5e-5, steps=1018, tokens=125.0e6, seq_len=4096, loss="sft", epochs=0.70, rows_per_step=48),
    notes="Saga S2 = s2_canto source mix re-packed.", src="job_saga_s2.sh;s2_saga.log")
add("s3_saga_lr1e-5", stage="sft", parent="s2_saga_lr1.5e-5",
    data=("s3_saga", dict(teacher="Qwen3-30B-A3B-Instruct-2507 (rgen chat)", code_style="chat_explained", math_style="concise", replay_share=0.46)),
    hp=dict(lr=1e-5, emb_lr=1e-5, steps=297, tokens=40.0e6, seq_len=4096, loss="sft", epochs=1.29, rows_per_step=48),
    notes="Saga S3 = s3_canto source mix re-packed (resumed twice).", src="job_saga_s3.sh;s3_saga.log;s3_saga_resume2.log")
# Saga pod-M checkpoints judged on P0 only (HF export, vLLM)
add("saga_sft3", stage="sft", parent="saga_base", notes="pod-M saga_chat checkpoint sft3_x24q (= sagachat:sft3_x24q), HF export run with vLLM; only P0 judge suite.", src="epode:/opt/epode_ev2/results/saga_sft3/p0_meta.json")
add("saga_dpo3m", stage="dpo", parent="saga_sft3", notes="pod-M dpo3m_x24q (= sagachat:dpo3m_x24q), HF export via vLLM; only P0.", src="epode:/opt/epode_ev2/results/saga_dpo3m/p0_meta.json")
add("saga_tfF1", stage="tokfix", parent="saga_base", notes="pod-M tf_x24q_F1 token-fix checkpoint (= sagachat:tf_x24q_F1), HF export via vLLM; only P0.", src="epode:/opt/epode_ev2/results/saga_tfF1/p0_meta.json")

# ---- preference rounds (pairgen on-policy failure pairs)
PG = dict(teacher="verified teacher replies (Qwen3-30B-A3B-Instruct-2507 ifgen/kngen/behaviour/distill)", judge_selected=0)
for m, init, f, n_prompts, npairs in (("note", "s3_note_lr2e-5", "pairs_note_s3_note_lr2e-5.jsonl", 24000, 10301),
                                     ("verse", "s3_verse_lr1.5e-5", "pairs_verse_s3_verse_lr1.5e-5.jsonl", 30000, 10622),
                                     ("canto", "s3_canto_lr1e-5", "pairs_canto_s3_canto_lr1e-5.jsonl", 30000, 9204)):
    add(f"apo_{m}_{init}", stage="dpo", parent=init, data=([f], dict(PG, dpo_pref_imbalance=f"chosen longer {PAIRS[f]['chosen_longer']:.2f}; rejected = own greedy failure (no_stop dominant)")),
        hp=dict(APO), notes=f"APO round 1: pairgen {n_prompts} prompts, {npairs} pairs where the policy's greedy reply failed (no stop / repetition / copy / constraint / wrong MC).",
        src=f"job_pref.sh;pairgen.py;pref_{m}.log" + (";pref_canto_s3d.log" if m == "canto" else ""))
for m, init, f, npairs in (("note", "apo_note_s3_note_lr2e-5", "pairs_note_apo_note_s3_note_lr2e-5.jsonl", 8295),
                          ("verse", "apo_verse_s3_verse_lr1.5e-5", "pairs_verse_apo_verse_s3_verse_lr1.5e-5.jsonl", 6299),
                          ("canto", "apo_canto_s3_canto_lr1e-5", "pairs_canto_apo_canto_s3_canto_lr1e-5.jsonl", 4148)):
    add(f"apo_{m}_{init}", stage="dpo", parent=init, data=([f], dict(PG)), hp=dict(APO),
        notes=f"APO round 2 (PAIR_SEED=777, 24000 prompts, {npairs} pairs)." + (" Canto eval incomplete: chat_open/mtc/ifeval rescored locally." if m == "canto" else ""),
        src=f"job_pref.sh;pref2_{m}.log" + (";pref2_note_train.log" if m == "note" else ""))
for v, obj in (("dpobeta0.1", "dpo"), ("dpobeta0.1lnorm", "dpo_lnorm"), ("apo_zerobeta0.1", "apo_zero")):
    add(f"dpo_note_s2pilot_{v}", stage="dpo", parent="s2_note_lr3e-5", data=(["pairs_note_s2pilot.jsonl"], dict(PG, dpo_pref_imbalance="behaviour-only pairs, chosen much shorter (268 vs 690 tok)")),
        hp=dict(lr=2e-6, beta=0.1, loss=obj, epochs=1), notes="DPO pilot on S2 (1,603 behaviour pairs: no_stop/copy/repetition); only chat_open/mtc/ifeval." + (" lnorm: no learning (grad_norm ~0.1)." if "lnorm" in v else ""),
        src="job_dpo_pilot_note2.sh;dpo_pilot_note2.log;" + AUDIT)
# ---- anti-repetition rounds
ARX = dict(teacher="clean teacher replies from the model's S2 mix (capped length)", judge_selected=0)
add("antirep_note", stage="dpo", parent="s4_note_lr2e-5", data=(["pairs_antirep_note_mix.jsonl"], dict(ARX, dpo_pref_imbalance="anti-rep part chosen shorter (chosen_longer 0.14); chosen cap 700 chars")),
    hp=dict(APO), notes="Anti-repetition round 1 (12,000 long-form prompts, 1,536-token budget, cap 700): 1,907 anti-rep + 2,000 failure pairs from apo2 round.", src="job_antirep.sh;antirep.py;antirep_note.log;" + TRANSCRIPT)
add("antirep2_note", stage="dpo", parent="antirep_note", data=(["pairs_antirep2_note_mix.jsonl"], dict(ARX, dpo_pref_imbalance="all pairs anti-repetition, chosen shorter (chosen_longer 0.15)")),
    hp=dict(APO), notes="Anti-repetition round 2 (AR_SEED 777): 1,054 new + 1,907 round-1 anti-rep pairs. Job comment: the two rounds cut IFEval 28.7 -> 24.6 (short chosen taught under-writing).",
    src="job_antirep.sh;antirep2_note.log;job_ifrec.sh;" + TRANSCRIPT)
add("antirep_verse", stage="dpo", parent="apo_verse_apo_verse_s3_verse_lr1.5e-5", data=(["pairs_antirep_verse_mix.jsonl"], dict(ARX, dpo_pref_imbalance="anti-rep part chosen shorter; cap 1200 chars")),
    hp=dict(APO), notes="Anti-repetition round 1: 1,465 anti-rep + 2,000 failure pairs.", src="job_antirep.sh;antirep_verse.log;" + TRANSCRIPT)
add("antirep2_verse", stage="dpo", parent="antirep_verse", data=(["pairs_antirep2_verse_mix.jsonl"], dict(ARX, dpo_pref_imbalance="all anti-rep, chosen shorter (chosen_longer 0.19)")),
    hp=dict(APO), notes="Anti-repetition round 2: 680 new + 1,465 round-1 pairs. P0 responses not judged.", src="job_antirep.sh;antirep2_verse.log;" + TRANSCRIPT)
add("antirep_canto", stage="dpo", parent="apo_canto_s3_canto_lr1e-5", data=(["pairs_antirep_canto_mix.jsonl"], dict(ARX)),
    hp=dict(APO), notes="Anti-repetition round (10,000 prompts, cap 2000): 717 anti-rep + 2,000 round-1 failure pairs.", src="job_antirep.sh;antirep_canto.log;" + TRANSCRIPT)
add("ifrec_note", stage="dpo", parent="antirep2_note", data=(["pairs_ifrec_note_mix.jsonl"], dict(PG, dpo_pref_imbalance="chosen longer 0.65 (self-failure part 0.75)")),
    hp=dict(APO), notes="IF-recovery: 5,207 on-policy self-failure pairs (PAIR_SEED 999, 16k prompts) + 1,054 anti-rep pairs. P0 responses not judged.", src="job_ifrec.sh;ifrec_note.log;" + TRANSCRIPT)
add("lapo_note", stage="dpo", parent="antirep2_note", data=(["pairs_lapo_note.jsonl"], dict(teacher="teacher replies, length follows request (no 700 cap)", judge_selected=0, dpo_pref_imbalance="chosen longer 0.71 (377 vs 273 tok)")),
    hp=dict(APO), notes="Length-aware PO v1 (buckets long 30/cons 25/rep 20/multi 10/replay 15, 4,000 pairs). Over-corrected: replies 2x longer, stop 95, MTC 30.8 (job_lapo2 comment). P0 not judged.", src="job_lapo.sh;lapo.py;lapo_note.log")
add("lapo2_note", stage="dpo", parent="antirep2_note", data=(["pairs_lapo2_note.jsonl"], dict(judge_selected=0, dpo_pref_imbalance="chosen longer 0.55")),
    hp=dict(APO), notes="LAPO v2: 2,500 length-aware + 2,000 behaviour + 1,000 anti-rep pairs.", src="job_lapo2.sh;lapo2_note.log")
add("lapo3_note", stage="dpo", parent="antirep2_note", data=(["pairs_lapo3_note.jsonl"], dict(judge_selected=0, dpo_pref_imbalance="chosen longer 0.54")),
    hp=dict(APO), notes="LAPO v3: as v2 without the multi-turn bucket (it broke MTC cancel/correction 21-25% -> 4%).", src="job_lapo2.sh;lapo3_note.log;" + TRANSCRIPT)
add("lapo4_note", stage="dpo", parent="antirep_note", data=(["pairs_lapo4_note.jsonl"], dict(judge_selected=0, dpo_pref_imbalance="chosen longer 0.47")),
    hp=dict(APO), notes="LAPO v4: no long and no multi buckets, from antirep R1 (LAPO_TAG=4 LAPO_EXCL=long,multi).", src="job_lapo2.sh;lapo4_note.log;" + TRANSCRIPT)
QP = dict(teacher="Qwen3-1.7B / Qwen3-4B (non-thinking) replies, judged 1-10 by local Qwen3-30B-A3B-Instruct-2507 (chosen score>=8, <=900 tok)", judge_selected=1, judge_selected_long=1)
add("qp_note", stage="dpo", parent="s4_note_lr2e-5", data=(["pairs_qp_note.jsonl"], dict(QP, dpo_pref_imbalance="chosen longer 0.72 (385 vs 221 tok)")),
    hp=dict(APO), notes="Judge-selected quality pairs (6,000 prompts, 3,777 pairs). Broke stopping (stop 93.7 -> 75.7, loop 8.3 -> 22.7).", src="job_qp.sh;qpref.py;qp_nv.log;local:memory/small-models-short-outputs.md")
add("qp_verse", stage="dpo", parent="apo_verse_apo_verse_s3_verse_lr1.5e-5", data=(["pairs_qp_verse.jsonl"], dict(QP, dpo_pref_imbalance="chosen longer 0.76 (398 vs 207 tok)")),
    hp=dict(APO), notes="Judge-selected quality pairs (3,388). Eval incomplete: chat_open/mtc/ifeval rescored locally.", src="job_qp.sh;qp_nv.log")
add("qp_canto", stage="dpo", parent="apo_canto_s3_canto_lr1e-5", data=(["pairs_qp_canto.jsonl"], dict(QP, dpo_pref_imbalance="chosen longer 0.78 (409 vs 194 tok)")),
    hp=dict(APO), notes="Judge-selected quality pairs (2,773) on Canto APO1. Eval incomplete: chat_open/mtc/ifeval rescored locally.", src="job_qp_canto.sh;qp_canto.log")
add("qpmix_note", stage="dpo", parent="s4_note_lr2e-5", data=(["pairs_qpmix_note.jsonl"], dict(teacher=QP["teacher"], judge_selected=0.29, judge_selected_long=0, dpo_pref_imbalance="quality chosen <=700 chars + 315 brevity pairs; chosen longer 0.53")),
    hp=dict(APO), notes="Mixed round: 1,745 short quality + 4,000 behaviour + 315 brevity pairs (run qpmix_note2). P0 not judged.", src="job_qpmix.sh;qpmix_note2.log;" + TRANSCRIPT)
add("qpmix_verse", stage="dpo", parent="apo_verse_apo_verse_s3_verse_lr1.5e-5", data=(["pairs_qpmix_verse.jsonl"], dict(teacher=QP["teacher"], judge_selected=0.33, judge_selected_long=0, dpo_pref_imbalance="quality chosen <=1200 chars + 341 brevity pairs")),
    hp=dict(APO), notes="Mixed round: 2,143 quality + 4,000 behaviour + 341 brevity pairs. P0 not judged.", src="job_qpmix.sh;qpmix_verse2.log;" + TRANSCRIPT)
add("pref1s3_saga", stage="dpo", parent="s3_saga_lr1e-5", data=(["pairs_pref1s3_saga_mix.jsonl"], dict(PG)),
    hp=dict(APO, micro_pairs=2), notes="Saga pref round 1 on S3: 7,175 on-policy failure pairs + 1,193 anti-rep pairs in one APO-zero run.", src="job_saga_pref1.sh;job_saga_pairs.sh;pref1s3_saga.log;" + TRANSCRIPT)
# ---- IF-RL (verifier-reward on-policy rounds)
IFR = dict(teacher=None, judge_selected=0, dpo_pref_imbalance="chosen = passing sample nearest the median passing length (length-neutral)")
IFRL = [  # run, init, file, K, n_prompts, log, rescue
    ("ifrl1_note", "antirep_note", "pairs_ifrl1_note_mix.jsonl", 6, 6000, "ifrl1_note.log", 0),
    ("ifrl2_note", "ifrl1_note", "pairs_ifrl2_note_mix.jsonl", 6, 6000, "ifrl2_note.log", 0),
    ("ifrl3_note", "ifrl2_note", "pairs_ifrl3_note_mix.jsonl", 6, 6000, "ifrl3_note.log", 0),
    ("ifrl4_note", "ifrl3_note", "pairs_ifrl4_note_mix.jsonl", 8, 6000, "ifrl4_note.log", 0),
    ("ifrl5_note", "ifrl4_note", "pairs_ifrl5_note_mix.jsonl", 8, 6000, "ifrl5_note.log", 1),
    ("ifrl6_note", "ifrl4_note", "pairs_ifrl6_note_mix.jsonl", 8, 6000, "ifrl6_note.log", 1),
    ("ifrl7_note", "ifagg2_note", "pairs_ifrl7_note_mix.jsonl", 8, 8000, "ifrl7_note.log", 1),
    ("ifrl1_verse", "antirep_verse", "pairs_ifrl1_verse_mix.jsonl", 8, 6000, "ifrl1_verse.log", 1),
    ("ifrl1_canto", "antirep_canto", "pairs_ifrl1_canto_mix.jsonl", 6, 5000, "ifrl1_canto.log", 1),
    ("ifrl1_saga", "pref1s3_saga", "pairs_ifrl1_saga_mix.jsonl", 8, 6000, "ifrl1_saga.log", 1),
    ("ifrl2_saga", "ifrl1_saga", "pairs_ifrl2_saga_mix.jsonl", 8, 6000, "ifrl2_saga.log", 1),
]
for run, init, f, k, n, log, rescue in IFRL:
    tch = "Qwen3-30B-A3B-Instruct-2507 rescue for all-fail prompts" if rescue else None
    add(run, stage="rl", parent=init, data=([f], dict(IFR, teacher=tch)),
        hp=dict(APO, samples_per_prompt=k, sample_temp=0.8), notes=f"Verifier-reward on-policy round: {n} new constraint prompts x {k} samples (T 0.8); pairs pass vs fail of the same prompt" +
        (", adaptive curriculum + teacher rescue" if rescue else "") + "; +~1,000 anti-rep pairs. Trained with APO-zero (offline pairs).", src=f"job_ifrl*.sh;ifrl.py;{log};" + TRANSCRIPT)
for run, rounds, ep, n in (("ifagg_note", "4-6", 2, 10963), ("ifagg2_note", "1-6", 2, 19993), ("ifagg3_note", "1-6", 3, 19993), ("ifagg4_note", "1-7", 3, 24822)):
    add(run, stage="rl", parent="ifrl4_note", data=([f"pairs_{run}.jsonl"], dict(IFR, teacher="Qwen3-30B-A3B-Instruct-2507 rescue chosen for part of the pairs (rounds 5+)")),
        hp=dict(APO, epochs=ep), notes=f"Union of IF-RL rounds {rounds} verifier pairs + 1,000 anti-rep ({n} pairs), from round 4." + (" = released Note-0.5B-Instruct." if run == "ifagg3_note" else ""),
        src=f"job_{run.replace('_note', '')}.sh;{run}.log;local:posttrain_small/release_cards/Note-0.5B-Instruct.md")
for run, init, f, rounds, n, extra in (("ifaggA_verse", "antirep_verse", "pairs_ifaggA_verse.jsonl", "ifrl1_verse", 6647, "680 anti-rep"),
                                       ("ifaggB_verse", "antirep_verse", "pairs_ifaggB_verse.jsonl", "ifrl1_verse", 8112, "2,145 anti-rep (all)"),
                                       ("ifaggC_verse", "antirep_verse", "pairs_ifaggC_verse.jsonl", "ifrl1_verse + ifrl2_verse", 12214, "2,145 anti-rep"),
                                       ("ifaggA_canto", "antirep_canto", "pairs_ifaggA_canto.jsonl", "ifrl1_canto + ifrl2_canto", 7113, "717 anti-rep (all)")):
    add(run, stage="rl", parent=init, data=([f], dict(IFR, teacher="Qwen3-30B-A3B-Instruct-2507 rescue chosen (part) + verified teacher maths/code solutions (replay)", replay_share=round((2657 if "verse" in run else 2382) / n, 3))),
        hp=dict(APO, epochs=3), notes=f"Aggregated IF run: verifier pairs of {rounds} minus response_language pairs, chosen-longer capped at half, + {extra} + on-policy maths/code replay pairs ({n} total)." +
        (" = released Verse-1B-Instruct." if run == "ifaggB_verse" else "") + (" Eval incomplete: chat_open/mtc/ifeval(/gsm8k/math500) rescored locally." if run != "ifaggB_verse" else ""),
        src="job_ifaggx.sh;job_ifaggx2.sh;job_replay.sh;" + f"{run}.log;" + TRANSCRIPT)
add("attn_canto", stage="rl", parent="antirep_canto", data=(["pairs_ifrl1_canto_mix.jsonl"], dict(IFR, teacher="Qwen3-30B-A3B-Instruct-2507 rescue chosen (part)")),
    hp=dict(APO, epochs=2, trainable="attention only (regex \\.attn\\.)"), notes="Round-1 IF pairs, only attention weights trained (experts/FFN/embeddings frozen).", src="job_attnonly.sh;attn_canto.log;" + TRANSCRIPT)

# ---- merges
def merge(run, parts, notes, src):
    add(run, stage="merge", parent=parts[0][0], merge_parents=parts, hp=dict(merge_weight=parts[0][1]), notes=notes, src=src)


merge("merge_apo_note_apo_note_s3_note_lr2e-5_a0.7", [["apo_note_apo_note_s3_note_lr2e-5", 0.7], ["note_base", 0.3]], "Weight interpolation with the base (special rows 0-31 kept from tuned); tasks chat_open/mtc/ifeval + loglik.", "job_merge.sh;merge.py;mergeapo2_note_0.7.log;" + TRANSCRIPT)
merge("merge_apo_verse_s3_verse_lr1.5e-5_a0.7", [["apo_verse_s3_verse_lr1.5e-5", 0.7], ["s3_verse_lr1.5e-5", 0.3]], "Interpolation of APO1 with its S3 init.", "job_merge.sh;mergeapo_verse_0.7.log;" + TRANSCRIPT)
for a in ("0.85", "0.9"):
    merge(f"merge_antirep_note_a{a}", [["antirep_note", float(a)], ["note_base", round(1 - float(a), 2)]], "Interpolation with the base; eval incomplete (chat_open/mtc/ifeval rescored locally) + loglik.", f"job_merge.sh;merge_r1base_note_a{a}.log;" + TRANSCRIPT)
merge("merge_antirep_verse_a0.9", [["antirep_verse", 0.9], ["verse_base", 0.1]], "Interpolation with the base; eval incomplete (rescored locally) + loglik.", "job_merge.sh;merge_arbase_verse_a0.9.log;" + TRANSCRIPT)
for d in sorted(os.listdir(RES)) + ["mix_antirep_canto__apo_canto_s3_canto_lr1e-5_a0.5", "mix_ifaggA_canto__antirep_canto_a0.7", "mix_ifrl1_canto__antirep_canto_a0.5",
                                     "mix_ifrl1_verse__antirep_verse_a0.7", "mix_ifrl2_note__ifrl3_note_a0.5"]:
    m = re.match(r"mix_(.+)__(.+)_a([0-9.]+)$", d)
    if m and d not in R:
        a = float(m.group(3))
        merge(d, [[m.group(1), a], [m.group(2), round(1 - a, 2)]], "theta = a*first + (1-a)*second (both fine-tuned); special rows from first." +
              (" = released Canto-3.3B-Instruct." if d == "mix_ifrl1_canto__antirep_canto_a0.7" else ""), "job_mix.sh;job_mix2.sh;merge.py;" + TRANSCRIPT)
for mode in ("attn", "ffn", "hi_12", "lo_12"):
    add(f"pm_canto_{mode}", stage="merge", parent="antirep_canto", merge_parents=[["ifrl1_canto", None], ["antirep_canto", None]],
        hp=dict(merge_mode=mode), notes=f"Partial merge (pmerge.py mode {mode}): IF-trained ifrl1_canto tensors only for {mode} part, rest from antirep_canto; emb/head/norms from IF.",
        src="job_pmerge.sh;pm_canto_%s.log;%s" % (mode, TRANSCRIPT))

# refs
for d in sorted(os.listdir(RES)):
    if d.startswith("ref_"):
        add(d, stage="base", parent=None, family="ref",
            notes="External reference model on the same ev2 harness (vLLM, HF chat template" + (", thinking, reasoning protocol min_new 3584" if "reason" in d else ", enable_thinking=False" if "nothink" in d else "") + ").",
            src="epode:/opt/epode_ev2/results/%s/score.json" % d, suite="epode_ev2_reason" if "reason" in d else None)

# share of pairs whose REJECTED reply was generated by this run's own init in this round (stale pairs from earlier
# policies count as off-policy); derived from the mix composition printed in the logs + job args.
ON_POLICY = {
    "apo_note_s3_note_lr2e-5": 1.0, "apo_verse_s3_verse_lr1.5e-5": 1.0, "apo_canto_s3_canto_lr1e-5": 1.0,
    "apo_note_apo_note_s3_note_lr2e-5": 1.0, "apo_verse_apo_verse_s3_verse_lr1.5e-5": 1.0, "apo_canto_apo_canto_s3_canto_lr1e-5": 1.0,
    "dpo_note_s2pilot_dpobeta0.1": 1.0, "dpo_note_s2pilot_dpobeta0.1lnorm": 1.0, "dpo_note_s2pilot_apo_zerobeta0.1": 1.0,
    "antirep_note": round(1907 / 3907, 3), "antirep2_note": round(1054 / 2961, 3), "antirep_verse": round(1465 / 3465, 3),
    "antirep2_verse": round(680 / 2145, 3), "antirep_canto": round(717 / 2717, 3), "ifrec_note": round(5207 / 6261, 3),
    "lapo_note": 1.0, "lapo2_note": round(2500 / 5500, 3), "lapo3_note": round(2250 / 5250, 3), "lapo4_note": round(1000 / 4500, 3),
    "qp_note": 1.0, "qp_verse": 1.0, "qp_canto": 1.0, "qpmix_note": round(1745 / 6060, 3), "qpmix_verse": round(2143 / 6484, 3),
    "pref1s3_saga": 1.0, "ifrl1_note": 1.0, "ifrl2_note": round(3030 / 4030, 3), "ifrl3_note": round(3051 / 4051, 3),
    "ifrl4_note": round(3280 / 4280, 3), "ifrl5_note": round(3593 / 4593, 3), "ifrl6_note": round(3090 / 4090, 3),
    "ifrl7_note": round(4829 / 5829, 3), "ifrl1_verse": 1.0, "ifrl1_canto": round(2283 / 3000, 3), "ifrl1_saga": round(2840 / 3840, 3),
    "ifrl2_saga": round(2089 / 3089, 3), "ifaggA_verse": round(3990 / 6647, 3), "ifaggB_verse": round(3990 / 8112, 3),
    "ifaggC_verse": None, "ifaggA_canto": None, "ifagg_note": None, "ifagg2_note": None, "ifagg3_note": None, "ifagg4_note": None,
    "attn_canto": round(2283 / 3000, 3),
}

# --------------------------------------------------------------------------------------------- assemble rows
SKIP = {}
rows = []
all_dirs = set(os.listdir(RES)) | set(RESCORED)
for run, meta in R.items():
    d = RES / run
    scores, srcs, notes = {}, [], meta.get("notes", "")
    sj = load(d / "score.json")
    if sj:
        scores.update(chat_scores(sj["scores"])); srcs.append(f"epode:/opt/epode_ev2/results/{run}/score.json")
    elif run in RESCORED and RESCORED[run]:
        scores.update(chat_scores(RESCORED[run])); srcs.append(f"epode:/opt/epode_ev2/results/{run}/*.responses.jsonl (rescored: raw/epode/rescored_partial.jsonl)")
    ll = load(d / "loglik.json")
    if ll:
        scores.update(loglik_scores(ll["scores"])); srcs.append(f"epode:/opt/epode_ev2/results/{run}/loglik.json")
    else:
        lp = load(d / "loglik.partial.json")
        if lp:
            scores.update(loglik_scores(lp)); srcs.append(f"epode:/opt/epode_ev2/results/{run}/loglik.partial.json"); notes += " loglik from loglik.partial.json."
    fm = load(d / "fastmc.json")
    if run == "saga_base":
        fm = load(RES / "saga_base_fastmc/res.json")
    if fm:
        scores.update(fastmc_scores(fm)); srcs.append(f"epode:/opt/epode_ev2/results/{'saga_base_fastmc/res.json' if run == 'saga_base' else run + '/fastmc.json'}")
    p0 = load(d / "p0_score.json")
    if p0:
        scores.update(p0_scores(p0)); srcs.append(f"epode:/opt/epode_ev2/results/{run}/p0_score.json")
    for suf, pre in (("_ife", "ife_"), ("_mif", "mif_")):
        sj2 = load(RES / (run + suf) / "score.json")
        if sj2:
            s2 = chat_scores(sj2["scores"], pre)
            s2 = {k: v for k, v in s2.items() if not k.startswith(pre + "chat") and not k.startswith(pre + "mtc")}
            scores.update(s2); srcs.append(f"epode:/opt/epode_ev2/results/{run}{suf}/score.json")
    if run in IFHELD:
        h = IFHELD[run]
        scores.update(ifheld_held_out=h[0], ifheld_rewarded=h[1], ifheld_never_generated=h[2]); srcs.append("epode:/opt/epode_ev2/logs/" + h[3])
    if not scores:
        SKIP[run] = "no completed task"; continue
    fam = meta.get("family") or next((FAM[k] for k in FAM if re.search(rf"(^|_){k}(_|$|[0-9])", run) or run.endswith(k)), None)
    if fam is None:
        fam = FAM["note"] if "note" in run else FAM["verse"] if "verse" in run else FAM["canto"] if "canto" in run else FAM["saga"] if "saga" in run else "other"
    data = None
    if "data" in meta:
        spec, over = meta["data"]
        data = sft_data(spec, over) if isinstance(spec, str) else pair_data(spec, over)
        if not isinstance(spec, str):
            data["on_policy"] = ON_POLICY.get(run)
        if isinstance(spec, str):
            srcs.append(f"epode:/opt/epode_data2/mix/{spec}/pack/MIX_REPORT.json")
        else:
            srcs.append("epode:/opt/epode_data2/" + ",".join(spec) + " (raw/epode/pairstats_full.json)")
    def fix(s):
        s = s.strip()
        if s.startswith(("local:", "epode:", "podM:")):
            return s
        if s.endswith(".sh"):
            return "epode:/opt/epode_data2/" + s
        if s.endswith(".py"):
            return "local:posttrain_small/data2/" + s
        if ".log" in s:
            return "epode:/opt/epode_ev2/logs/" + s
        return s
    msrc = ";".join(fix(s) for s in meta.get("src", "").split(";") if s.strip())
    rows.append(dict(
        run_id="epode:" + run, family=fam, line="epode_ev2", eval_suite=meta.get("suite") or "epode_ev2", stage=meta["stage"],
        parent=("epode:" + meta["parent"]) if meta.get("parent") else None,
        merge_parents=[["epode:" + p, w] for p, w in meta["merge_parents"]] if meta.get("merge_parents") else None,
        scores=scores, data=data, hp=meta.get("hp"), notes=notes.strip(),
        source=";".join(srcs + [msrc])))

covered = {r["run_id"][6:] for r in rows}
for dname in sorted(all_dirs):
    base = re.sub(r"_(ife|mif)$", "", dname)
    if dname in covered or (base in covered and base != dname):
        continue
    if dname not in SKIP:
        SKIP[dname] = "not in lineage table" if dname not in R else SKIP.get(dname, "")
OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print(len(rows), "rows ->", OUT)
print("SKIPPED", json.dumps(SKIP, indent=0))
