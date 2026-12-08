#!/usr/bin/env python3
"""make_mix_1t.py ROOT [--stage s1] [--planned-B 850] [--extra-root DIR ...] [--exclude c1,c2] [--days-ahead 7]
Trainer --mix for the 1T plan, fix_blockers proposal; make_mix.py stays as is.
Differences from make_mix.py:
  * shares of LAUNCH_PROPOSAL_zh.md, with WITHIN-GROUP domain weights (code: real source >= 40%, tutorial web <= 35%, rewritten <= 25%);
    a group/domain with no chunk yet is reported as MISSING and its share is NOT silently spread over the others (exit 3);
  * epoch caps are checked per domain against the real stage budget (default 850B) -> exit 2 and a table of the unique tokens still needed;
  * start check (--days-ahead): every domain must hold >= days x 17.7B x share unique tokens (no domain may repeat in the first N days);
  * --exclude drops superseded chunks (e.g. synth_v_c000 once synth_v_cap_c000 exists); --extra-root adds chunks living elsewhere.
Prints the --mix string on stdout, the report on stderr."""
import argparse, glob, json, os, sys
TPD = 17.7e9
SH = dict(s1=dict(en_web=0.33, zh=0.215, code=0.17, math=0.15, ref=0.12, chat=0.004, fmt_follow=0.005, charlevel=0.005, synth=0.001))
WITHIN = dict(code=dict(code_src=0.50, code=0.35, code_syn=0.15))        # other groups: chunks weighted by tokens (as make_mix.py)
DOM2G = dict(nemohq="en_web", dclm="en_web", fwedu4="en_web", web_misc="en_web", web_syn="en_web", se="ref", wiki="ref", sci="ref", ref_long="ref",
             bench_train="ref", zh="zh", zh_ref="zh", zh_syn="zh", code="code", code_src="code", code_syn="code", math_web="math", math_syn="math",
             synth_misc="synth", synth_verified="synth", synth_v="synth", synth_v_cap="synth", chat="chat", fmt_follow="fmt_follow", ifcons="charlevel")
CAP = dict(en_web=1.5, zh=1.5, code=2.5, code_src=2.5, code_syn=2.0, math=2.5, math_syn=2.0, ref=3.0, synth=2.0, chat=4.0, fmt_follow=4.0, charlevel=4.0,
           web_syn=1.0, zh_syn=1.0, web_misc=1.0)
ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--stage", default="s1"); ap.add_argument("--planned-B", type=float, default=850)
ap.add_argument("--extra-root", action="append", default=[]); ap.add_argument("--exclude", default="")
ap.add_argument("--exclude-domains", default="synth_v,web_misc", help="domains kept out of s1 (synth_v replaced by synth_v_cap; web_misc dropped); later chunks of these domains are ignored too"); ap.add_argument("--days-ahead", type=float, default=5)
ap.add_argument("--launch-fallback", action="store_true", help="launch ASAP. Missing code_src/code_syn -> the code share goes to the code chunks that exist; missing fmt_follow/charlevel -> their share goes to chat; until the first restart adds the missing domains. Full-s1 epoch caps are then only WARNINGS (restarts rebalance); the gate is the --days-ahead start check")
a = ap.parse_args(); ex = set(filter(None, a.exclude.split(",")))
ch = []
for r in [a.root] + a.extra_root:
    for f in glob.glob(f"{r}/*/CHUNK.json"):
        c = json.load(open(f)); d = os.path.basename(os.path.dirname(f))
        if d in ex or "_c" not in d or c["group"] in set(filter(None, a.exclude_domains.split(","))): continue
        ch.append((d, c["group"], c["stats"]["tokens"]))
dom = {}
for d, g, t in ch: dom.setdefault(g, []).append((d, t))
grp = {}
for g, lst in dom.items(): grp.setdefault(DOM2G.get(g, g), {})[g] = lst
sh = dict(SH[a.stage]); mix = []; bad = missing = False; rep = []
if a.launch_fallback:
    if "fmt_follow" not in grp and "chat" in grp:     # chat (0.88B unique) can carry fmt_follow's 0.5% for the first days: 0.9% x 88.5B = 0.80B
        sh["chat"] += sh.pop("fmt_follow"); rep.append(f"FALLBACK fmt_follow missing -> its share goes to chat (now {sh['chat']:.4f}) until the first restart")
    for G in [g for g in list(sh) if g not in grp]:   # anything else missing (e.g. charlevel): spread over the present groups pro rata
        v = sh.pop(G); z = sum(sh.values())
        for g in sh: sh[g] += v * sh[g] / z
        rep.append(f"FALLBACK {G} missing -> its {v:.4f} spread pro rata over the present groups until the first restart")
short = False
for G, share in sh.items():
    doms = grp.get(G, {})
    if not doms: missing = True; rep.append(f"{G:10s} MISSING (share {share}) - no chunk yet"); continue
    w = WITHIN.get(G)
    if w:
        miss = [d for d in w if d not in doms]
        if miss:
            if a.launch_fallback: rep.append(f"FALLBACK {G}: within-group domains missing {miss} -> share renormalised over {[d for d in w if d in doms]} until the first restart")
            else: missing = True; rep.append(f"{G:10s} within-group domains missing: {miss} (weights {w})")
        wz = {d: w[d] for d in w if d in doms}; z = sum(wz.values()) or 1; dw = {d: share * v / z for d, v in wz.items()}
    else:
        tot = sum(t for lst in doms.values() for _, t in lst); dw = {d: share * sum(t for _, t in lst) / tot for d, lst in doms.items()}
    for d, s in dw.items():
        u = sum(t for _, t in doms[d]); cons = a.planned_B * 1e9 * s; ep = cons / max(1, u); cap = CAP.get(d, CAP.get(G, 1.5))
        need = cons / cap; start = a.days_ahead * TPD * s
        flag = ("EPOCH>CAP " if ep > cap else "") + ("START-SHORT " if u < start else "")
        bad |= ep > cap; short |= u < start
        rep.append(f"{G:10s} {d:10s} share {s:.4f} unique {u / 1e9:7.2f}B consumed {cons / 1e9:7.1f}B epochs {ep:5.2f} (cap {cap}) "
                   f"need>= {need / 1e9:6.1f}B start>= {start / 1e9:5.1f}B {flag}")
        for c, t in doms[d]: mix.append(f"{c}={s * t / u:.6f}")
print("\n".join(rep), file=sys.stderr)
print(",".join(mix))
if a.launch_fallback:
    if bad: print("WARNING: some domains exceed their full-s1 epoch cap with today's chunks; restarts with new chunks must fix this", file=sys.stderr)
    sys.exit(4 if short else 0)
sys.exit(3 if missing else 2 if bad else 4 if short else 0)
