#!/usr/bin/env python3
"""Records (bench_gain_predictor/records/SCHEMA.md format) for the evaluations that are not in the v1 tables yet.

Inputs (read-only copies, fetched 2026-11-29 into evalsci/raw/):
  raw/epode/results/<run>/{score,loglik,fastmc}.json, <run>_ife/score.json, <run>_mif/score.json     (Epode pod ev2)
  raw/podM/opt/saga_chat/eval/dense2b_rows.jsonl                                                      (pod M)
Run facts (parents, pair counts, epochs) come from the Epode pod job queue and logs, read-only:
  /opt/epode_ev2/lq (job cmd lines), /opt/epode_ev2/logs/{ifrl3,ifagg1,ifagg2,replay}_saga.log, /opt/epode_data2/job_ifaggx_saga.sh
Output: predictor_v2/records_new/{epode_ev2_new,saga2b_new}.jsonl. Unknown facts are null (never invented).
The score-conversion functions are copied from bench_gain_predictor/scripts/build_epode_ev2.py (that script cannot be
imported: it writes its own records file on import).
"""
import json, os
from pathlib import Path

H = Path(__file__).resolve().parent
RAW = H.parent / 'raw'
RES = RAW / 'epode' / 'results'
OUT = H / 'records_new'
LQ = 'epode:/opt/epode_ev2/lq (job command lines)'


def P(x, nd=2):
    return None if x is None else round(100 * x, nd)


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


MTC_TYPES = ["are_you_sure", "cancel", "clarify", "correction", "keep_lang", "keep_length", "number_only", "only_date", "second", "shorter"]


def chat_scores(sc, prefix=""):                      # copy of build_epode_ev2.chat_scores
    out = {}
    if "chat_open" in sc:
        c = sc["chat_open"]
        out.update({"stop_rate": P(c.get("natural_stop")), "loop": P(c.get("repetition")), "chat_mean_tokens": round(c["mean_tokens"], 1),
                    "chat_zh_stop": P(c.get("zh_natural_stop")), "chat_en_stop": P(c.get("en_natural_stop")),
                    "chat_zh_loop": P(c.get("zh_repetition")), "chat_en_loop": P(c.get("en_repetition"))})
    if "mtc" in sc:
        m = sc["mtc"]; out["mtc"] = P(m.get("pass_rate")); out["mtc_mean_tokens"] = round(m["mean_tokens"], 1)
        for t in MTC_TYPES:
            if f"type_{t}" in m: out[f"mtc_{t}"] = P(m[f"type_{t}"])
        for l in ("en", "zh"):
            if f"lang_{l}" in m: out[f"mtc_{l}"] = P(m[f"lang_{l}"])
    if "ifeval" in sc:
        i = sc["ifeval"]
        out.update({"ifeval_ps": P(i.get("prompt_level_strict_acc")), "ifeval_il": P(i.get("inst_level_strict_acc")),
                    "ifeval_pl": P(i.get("prompt_level_loose_acc")), "ifeval_ll": P(i.get("inst_level_loose_acc")),
                    "ifeval_stop": P(i.get("natural_stop")), "ifeval_loop": P(i.get("repetition")), "ifeval_mean_tokens": round(i["mean_tokens"], 1)})
    if "multiif" in sc and "all_avg" in sc["multiif"]:
        m = sc["multiif"]; out["multiif"] = P(m["all_avg"]); out["multiif_en"] = P(m.get("English_avg")); out["multiif_zh"] = P(m.get("Chinese_avg"))
        for t in (1, 2, 3):
            out[f"multiif_t{t}_ps"] = P(m.get(f"all_t{t}_prompt_strict")); out[f"multiif_t{t}_is"] = P(m.get(f"all_t{t}_inst_strict"))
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


def scores_of(run):
    sc, src = {}, []
    sj = load(RES / run / 'score.json')
    if sj:
        sc.update(chat_scores(sj['scores'])); src.append(f'epode:/opt/epode_ev2/results/{run}/score.json')
    for suf, pre in (('_ife', 'ife_'), ('_mif', 'mif_')):
        s2 = load(RES / (run + suf) / 'score.json')
        if s2:
            sc.update(chat_scores(s2['scores'], pre)); src.append(f'epode:/opt/epode_ev2/results/{run}{suf}/score.json')
    ll = load(RES / run / 'loglik.json')
    if ll:
        sc.update({LL[k]: P(v) for k, v in ll['scores'].items() if k in LL}); src.append(f'epode:/opt/epode_ev2/results/{run}/loglik.json')
    fm = load(RES / run / 'fastmc.json')
    if fm:
        if fm.get('avg8') is not None: sc['fastmc_avg8'] = fm['avg8']
        if (fm.get('mmlu') or {}).get('acc') is not None: sc['fastmc_mmlu'] = fm['mmlu']['acc']
        src.append(f'epode:/opt/epode_ev2/results/{run}/fastmc.json')
    if 'multiif' not in sc and 'mif_multiif' in sc:
        sc['multiif'] = sc['mif_multiif']
    return sc, src


APO = dict(lr=5e-6, beta=0.1, loss='apo_zero')
REPLAY = 'maths/code replay pairs from ifrl1_saga answers (replay_saga.log: wrong_answer 911, truncated_code 1178, broken_code 90, soft_repetition 87, no_stop 38, repetition 6; chosen longer 76%, median 1.66x)'


def rec(run, stage, parent, data=None, hp=None, merge_parents=None, notes='', extra_src=''):
    sc, src = scores_of(run)
    return dict(run_id=f'epode:{run}', family='saga7b' if 'saga' in run else 'canto3.3b', line='epode_ev2', eval_suite='epode_ev2', stage=stage,
                parent=f'epode:{parent}' if parent else None, merge_parents=merge_parents, scores=sc, data=data, hp=hp, notes=notes,
                source=';'.join(src + ([extra_src] if extra_src else [])))


def main():
    OUT.mkdir(exist_ok=True); rows = []
    rows.append(rec('ifrl3_saga', 'rl', 'ifrl2_saga',
                    data=dict(dom_if=round(2004 / 3004, 3), dom_behavior=round(1000 / 3004, 3), dom_antirep=round(1000 / 3004, 3), rows=3004,
                              verified=round(2004 / 3004, 3), on_policy=round(2004 / 3004, 3), teacher='Qwen3-30B-A3B-Instruct-2507 rescue for all-fail prompts',
                              judge_selected=0, dpo_pref_imbalance='chosen = passing sample nearest the median passing length (length-neutral)'),
                    hp=dict(APO, epochs=2, samples_per_prompt=12, sample_temp=0.8),
                    notes='IF-RL round 3 on Saga (K=12 samples; 2,004 verifier pairs + ~1,000 anti-rep; pair count from posttrain_small/README_zh.md 4.3).',
                    extra_src='epode:/opt/epode_ev2/logs/ifrl3_saga.log;local:posttrain_small/README_zh.md#4.3'))
    n1 = 10601
    rows.append(rec('ifagg1_saga', 'rl', 'pref1s3_saga',
                    data=dict(dom_if=round(7291 / n1, 3), dom_behavior=round(1000 / n1, 3), dom_antirep=round(1000 / n1, 3),
                              dom_math=round(911 / n1, 3), dom_code=round(1269 / n1, 3), rows=n1, verified=round((7291 + 2310) / n1, 3),
                              chosen_longer_share=round((3342 + 0.76 * 2310) / n1, 3), replay_share=round(2310 / n1, 3),
                              teacher='DeepSeek (deepseek-chat) rescue for all-fail IF prompts; teacher maths solutions in replay chosen',
                              judge_selected=0, on_policy=None),
                    hp=dict(APO, epochs=3, steps=994),
                    notes='Aggregated IF run from pref1s3: verifier pairs of IF-RL rounds 1-3 (DeepSeek re-rescued) minus response_language, '
                          'chosen-longer capped at half (3,342 of 7,291) + 1,000 anti-rep + 2,310 ' + REPLAY + '.',
                    extra_src='epode:/opt/epode_ev2/logs/ifagg1_saga.log;epode:/opt/epode_data2/job_ifaggx_saga.sh;' + LQ))
    n2 = 9423
    rows.append(rec('ifagg2_saga', 'rl', 'ifrl3_saga',
                    data=dict(dom_if=round(7291 / n2, 3), dom_behavior=round(1000 / n2, 3), dom_antirep=round(1000 / n2, 3),
                              dom_math=round(911 / n2, 3), dom_code=round(91 / n2, 3), rows=n2, verified=round((7291 + 1132) / n2, 3),
                              chosen_longer_share=None, replay_share=round(1132 / n2, 3),
                              teacher='DeepSeek (deepseek-chat) rescue for all-fail IF prompts; teacher maths solutions in replay chosen',
                              judge_selected=0, on_policy=None),
                    hp=dict(APO, epochs=2),
                    notes='Same aggregate as ifagg1 but from ifrl3_saga, 2 epochs, replay without the 1,178 truncated-code pairs (pairs_replay_saga_notrunc, 1,132).',
                    extra_src='epode:/opt/epode_ev2/logs/ifagg2_saga.log;' + LQ))
    for a in (0.5, 0.7):
        run = f'mix_ifagg2_saga__ifrl3_saga_a{a}'
        rows.append(rec(run, 'merge', 'ifagg2_saga', hp=dict(merge_weight=a),
                        merge_parents=[['epode:ifagg2_saga', a], ['epode:ifrl3_saga', round(1 - a, 2)]],
                        notes='theta = a*ifagg2 + (1-a)*ifrl3 (job_mix2.sh).', extra_src='epode:/opt/epode_data2/job_mix2.sh;' + LQ))
    cb = rec('canto_base', 'base', None,
             notes='Canto-3.3B-Base, FULL ev2 re-eval of 2026-11-29 (ev_canto_base.log) replacing the partial rescored eval of the v1 table.',
             extra_src='epode:/opt/epode_ev2/logs/ev_canto_base.log')
    cb['family'] = 'canto3.3b'; rows.append(cb)
    with open(OUT / 'epode_ev2_new.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    # Saga 2B dense KD steps (pod M); step 500 is already in v1 (pre:saga2b_dense_kd_s500, parent = teacher chat5)
    d2 = [json.loads(l) for l in open(RAW / 'podM/opt/saga_chat/eval/dense2b_rows.jsonl')]
    out2 = []
    prev = 'pre:saga2b_dense_kd_s500'
    for r in d2:
        step = int(r['name'].split('_')[-1])
        if step == 500:
            continue
        rid = f'pre:saga2b_dense_kd_s{step}'
        out2.append(dict(run_id=rid, family='saga2b', line='saga_chat', eval_suite='saga_chat_rows', stage='cpt', parent=prev, merge_parents=None,
                         scores={k: v for k, v in r.items() if k != 'name'},
                         data=dict(dom_web=0.325, dom_knowledge=0.1125, dom_code=0.2188, dom_math=0.0938, dom_chat=0.25, distill_share=1.0,
                                   teacher='Chat v5 (chat5_x24q step 111) + Coder v4 (coder4_x24q step 86)'),
                         hp=dict(lr=1e-4, steps=500, seq_len=4096, rope_theta_change=0, loss='kd_kl (beta 0.5) + per-layer local reconstruction, ce_w 0'),
                         notes=f'Saga 2B dense KD, step {step} of 4000 (continues the previous 500 steps of the same run, same data).',
                         source='podM:/opt/saga_chat/eval/dense2b_rows.jsonl;podM:/opt/saga_chat/eval/dense2b_step_%06d/{mc.json,genA/summary.json}' % step))
        prev = rid
    with open(OUT / 'saga2b_new.jsonl', 'w') as f:
        for r in out2:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('records', len(rows), 'epode;', len(out2), 'saga2b')


if __name__ == '__main__':
    main()
