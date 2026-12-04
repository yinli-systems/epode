#!/usr/bin/env python3
"""compare_router.py ARM....
Router-bias A/B against arm A (the flagship's sign rule, same start, same rows 7001..7150). From each run log (every 10 steps: cv_layers =
per-MoE-layer load cv of that step, load_max / load_min / dead; step_audit every step: loss on the full batch, time):
  oscillation : mean cv and mean |jump| between consecutive logs for MoE layers 0 and 1; mean cv of layers 2-3 and of the deep layers 4-23;
                the same over the LAST 5 logs (after the new rule had 100+ steps to settle)
  extremes    : p95 / max of load_max (busiest expert vs the mean), min load_min, max dead
  loss        : mean (arm - A) of loss_full on the same steps (same rows), per 50-step window
  speed       : mean seconds per step
Pass (12-04 23:59, 30-step arms with logs every 2 steps): after step 7010 layer-1 cv mean <= half of A's mean and max <= A's mean, layer-0 max <= 1.5x A's mean; mean cv not above A's in every group, loss within +0.002 of A, dead 0, speed not slower
by > 2%. Prints ROUTER_AB {...} and writes /opt/exp/eval/router_ab.json."""
import json, os, statistics as st, sys
END = int(os.environ.get("STEP_END", "7150"))   # 12-04 23:59: short router arms (30 steps, logs every 2 steps)
def load(arm):
    logs, aud = [], {}
    for l in open(f"/opt/exp/runs/{arm}.log"):
        try: j = json.loads(l)
        except Exception: continue
        if "cv_layers" in j and 7000 < j["step"] <= END: logs.append(j)
        if j.get("event") == "step_audit" and 7000 < j["step"] <= END: aud[j["step"]] = (j["loss_full"], j["time"])
    return logs, aud
def jumps(v): return st.mean(abs(v[i] - v[i - 1]) for i in range(1, len(v))) if len(v) > 1 else None
def summary(arm, ref_aud=None):
    logs, aud = load(arm); cv = [x["cv_layers"] for x in logs]
    g = lambda rows, sl: round(st.mean(st.mean(r[sl]) for r in rows), 3)
    tail = cv[-5:]
    s = dict(n_logs=len(cv), L0=g(cv, slice(0, 1)), L1=g(cv, slice(1, 2)), L2_3=g(cv, slice(2, 4)), deep=g(cv, slice(4, None)),
             L0_jump=round(jumps([r[0] for r in cv]), 3), L1_jump=round(jumps([r[1] for r in cv]), 3),
             L1_jump_lag10=round(jumps([x["cv_layers"][1] for x in logs if x["step"] % 10 == 0]) or 0, 3),   # same spacing as arm A's logs
             last5=dict(L0=g(tail, slice(0, 1)), L1=g(tail, slice(1, 2)), L2_3=g(tail, slice(2, 4)), deep=g(tail, slice(4, None)),
                        L1_jump=round(jumps([r[1] for r in tail]), 3)),
             L1_after10=dict(mean=round(st.mean([x["cv_layers"][1] for x in logs if x["step"] > 7010] or [0]), 3),
                             max=round(max([x["cv_layers"][1] for x in logs if x["step"] > 7010] or [0]), 3),
                             L0_max=round(max([x["cv_layers"][0] for x in logs if x["step"] > 7010] or [0]), 3)),
             load_max_p95=round(sorted(x["load_max"] for x in logs)[int(0.95 * (len(logs) - 1))], 2), load_max_max=round(max(x["load_max"] for x in logs), 2),
             load_min_min=round(min(x["load_min"] for x in logs), 3), dead_max=max(x["dead"] for x in logs))
    st_ = sorted(aud); s["s_per_step"] = round((aud[st_[-1]][1] - aud[st_[0]][1]) / max(1, len(st_) - 1), 2)
    if ref_aud:
        for lo in (7001, 7011, 7021, 7051, 7101):
            d = [aud[k][0] - ref_aud[k][0] for k in range(lo, lo + 10) if k in aud and k in ref_aud]
            if d: s[f"loss_minus_A_{lo}"] = round(st.mean(d), 4)
        d = [aud[k][0] - ref_aud[k][0] for k in aud if k in ref_aud]; s["loss_minus_A_all"] = round(st.mean(d), 4); s["n_loss"] = len(d)
    return s, aud
END_A = END; END = 7150; A, Aaud_full = summary("armA"); END = END_A   # A's oscillation over its whole run (stationary), its losses on the same steps
Aaud = {k: v for k, v in Aaud_full.items() if k <= END}; R = {"armA": A}
for arm in sys.argv[1:]:
    s, _ = summary(arm, Aaud)
    s["pass"] = dict(damped=s["L1_after10"]["mean"] <= A["L1"] / 2 and s["L1_after10"]["max"] <= A["L1"] and s["L1_after10"]["L0_max"] <= A["L0"] * 1.5,
                     cv=all(s[k] <= A[k] * 1.02 for k in ("L0", "L1", "L2_3", "deep")), loss=s.get("loss_minus_A_all", 1) <= 0.002,
                     dead=s["dead_max"] == 0, speed=s["s_per_step"] <= A["s_per_step"] * 1.02)
    s["PASS"] = all(s["pass"].values()); R[arm] = s
json.dump(R, open("/opt/exp/eval/router_ab.json", "w"), indent=1)
for k, v in R.items(): print("ROUTER_AB", k, json.dumps(v))
