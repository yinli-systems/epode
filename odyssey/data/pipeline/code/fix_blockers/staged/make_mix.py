#!/usr/bin/env python3
"""make_mix.py ROOT [--stage s1] [--planned-B 850] - trainer --mix string from the built chunks (ROOT/<chunk>/CHUNK.json).
Group shares from STAGES_zh.md (s1); inside a group each chunk is weighted by its tokens. Prints the expected epochs per group for the
planned stage tokens and FAILS (exit 2) if any group would exceed its epoch cap (top-tier 4 / high 2.5 / web 1.5)."""
import sys, glob, json, os, argparse
# STAGES_zh.md group shares. Domains (reels dirs) map to groups;
# inside a group, chunks are weighted by their tokens.
SH = dict(s1=dict(en_web=0.31, zh=0.215, code=0.17, math=0.15, ref=0.10, synth=0.025, chat=0.015, charlevel=0.005))  # more dialogue + high-quality synthetic (chat 0.5->1.5%, synth 1->2.5%, from en_web/zh)
DOM2G = dict(nemohq="en_web", dclm="en_web", fwedu4="en_web", web_misc="en_web", se="en_web", wiki="ref", sci="ref", ref_long="ref", bench_train="ref",
             zh="zh", zh_ref="zh", zh_syn="zh", web_syn="en_web", code="code", code_src="code", code_syn="code", math_web="math", math_syn="math", synth_misc="synth", synth_verified="synth", synth_v="synth",
             chat="chat", ifcons="charlevel")
CAP = dict(en_web=1.5, zh=1.5, code=2.5, math=2.5, ref=3.0, synth=2.0, chat=4.0, charlevel=4.0)
ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--stage", default="s1"); ap.add_argument("--planned-B", type=float, default=850); a = ap.parse_args()
ch = [json.load(open(f)) for f in glob.glob(f"{a.root}/*/CHUNK.json")]; tok = {}
for c in ch: tok.setdefault(DOM2G.get(c["group"], c["group"]), []).append((c["chunk"], c["stats"]["tokens"]))
sh = {g: v for g, v in SH[a.stage].items() if g in tok}; z = sum(sh.values()); mix = []; bad = False
for g, lst in tok.items():
    gt = sum(t for _, t in lst); share = sh.get(g, 0) / z if z else 0; ep = a.planned_B * 1e9 * share / max(1, gt)
    print(f"{g}: unique {gt / 1e9:.2f}B share {share:.3f} -> epochs over {a.planned_B:.0f}B = {ep:.2f} (cap {CAP.get(g)})", file=sys.stderr)
    bad |= ep > CAP.get(g, 1.5)
    for c, t in lst: mix.append(f"{c}={share * t / gt:.6f}")
print(",".join(mix)); sys.exit(2 if bad else 0)
