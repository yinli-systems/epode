"""ledger_quick.py: decon-complete tok17 estimate per STAGES group (pre-dedup; zst bytes x 3.2 / bytes-per-token) + reels tokens built."""
import json, glob, os, collections
R = "/opt/fd1t"; cuts = json.load(open(f"{R}/code/accepted_cuts.json"))
G = dict(nemohq="en_web", dclm="en_web", fwedu4="en_web", web_misc="en_web", se="en_web", wiki="ref", sci="ref", ref_long="ref", bench_train="ref", zh="zh", zh_ref="zh",
         code="code", code_syn="code", math_web="math", math_syn="math", synth_misc="synth")
BPT = dict(en_web=4.6, en_ref=4.14, math=3.6, code=3.63, zh=3.95)
agg = collections.Counter(); n = collections.Counter()
for s, c in [(k, v) for k, v in cuts.items() if not k.startswith("_")]:
    fs = [f for f in glob.glob(f"{R}/decon/text/{c['group']}/{s}/part-*.jsonl.zst") if os.path.exists(f + ".cdone")]
    g = G.get(c["domain"], c["domain"]); agg[g] += sum(os.path.getsize(f) for f in fs) * 3.2 / BPT.get(c["group"], 4.2) / 1e9; n[g] += len(fs)
built = collections.Counter()
for cj in glob.glob(f"{R}/reels_s1/*/CHUNK.json"):
    c = json.load(open(cj)); built[G.get(c["group"], c["group"])] += c["stats"]["tokens"] / 1e9
print("group\tdecon_done_B(pre-dedup est)\tshards\treels_built_B")
for g in ["en_web", "zh", "code", "math", "ref", "synth"]: print(f"{g}\t{agg[g]:.1f}\t{n[g]}\t{built[g]:.2f}")
print(f"TOTAL\t{sum(agg.values()):.1f}\t{sum(n.values())}\t{sum(built.values()):.2f}")
