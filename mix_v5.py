"""mix7b65_v4.env -> mix7b65_v5.env (draft of 2026-11-13, NOT deployed): more passes over the data that targets the
weaknesses measured at step 16500 (reports/restart_plan_v6.md, part 3). Only audited, decontaminated domains that are
already on the pods; weights only, no new build. To be applied at a later restart, after the stability fix has held.

Why passes: mix v4 gives every benchmark-format set ONE pass spread over steps 15500-76800, so by step 16500 the model
had seen 1.6% of each set (about 400 ten-option questions, 200 PIQA items). The item-level audit of step 16500 shows
format habits that this is too slow to correct: ten-option questions answered A/B in 79% of cases, yes/no answered
"no" in 68%, option E chosen in 9.9% of five-option questions.

  format sets of the weak benchmarks        1 -> 3 passes   (ten- and four-option MCQ, HellaSwag, PIQA, WinoGrande, CSQA,
                                                             ARC, QASC, SIQA, logic MC, AQuA, GSM8K and MATH layouts, CoT sets)
  other format sets                         1 -> 2 passes
  verified worked solutions                 gsmx19 1.5 -> 4, gsmmeta19 1 -> 2, mathshort19 1 -> 3, logic20 1.5 -> 3
  from the decay mix into the stable mix    msol16o_gsm / msol16o_sol (2.5% wrong in the audit) 2 passes, how-to and
                                             counterfactual commonsense (cs15_howto, cs15_cf, cs15_facts, cs15_story) 1 pass,
                                             docstring -> code (code_he 1 pass, code15_inst / code15_comp 2 passes),
                                             OpenBookQA-style science facts (obqa15_arcsci, obqa15_qasc) 2 passes
Not in this draft (need a build or a key check first): cs15_mc (gold E in 4.2% of items), b17_boolq (not balanced),
mcq10_19 (about 5% wrong keys). Never: omr_reason, math15_r1, tiny_math, sci15_qa, sci15_sol, dmath16 (26-68% wrong in the audit).
The 4-pass cap over the whole run still holds: these sets are not in the decay mix.

usage: mix_v5.py mix7b65_v4.env mix7b65_v5.env START_STEP SIZES.json
       SIZES: per-worker tokens on this pod of the domains that are new in the stable mix (NEW below)"""
import json, re, sys
src, dst, start, sizes = sys.argv[1], sys.argv[2], int(sys.argv[3]), json.load(open(sys.argv[4]))
T4 = (76800 - 15500) * 1048576; T5 = (76800 - start) * 1048576
WEAK = ['b17_mmlupro_style', 'b18_mcq10', 'b18_mcq4', 'b17_mmlu_aux', 'b17_hellaswag', 'b17_piqa', 'b17_winogrande', 'b17_csqa', 'b17_arc', 'b18_arc',
        'b17_qasc', 'b17_siqa', 'b17_logic_mc', 'b17_aqua', 'b17_gsm8k', 'b17c_gsm8k_cot', 'b17c_gsm8k_native', 'b17_math', 'b17c_math_minerva',
        'b17_cot_ecqa', 'b17_cot_strategyqa']
OTHER = ['b17_sciq', 'b17_triviaqa', 'b17c_triviaqa', 'b17_nq', 'b17c_nq', 'b17_squad', 'b17_drop', 'b17c_drop', 'b17_coqa', 'b17_race', 'b17_medmcqa', 'b17_medqa']
OLD = dict(gsmx19_native=1.5, gsmx19_cot=1.5, gsmmeta19=1.0, mathshort19_minerva=1.0, mathshort19_plain=1.0, logic20=1.5)   # passes in v4
PASSES = dict(gsmx19_native=4.0, gsmx19_cot=4.0, gsmmeta19=2.0, mathshort19_minerva=3.0, mathshort19_plain=3.0, logic20=3.0)
for f in WEAK: OLD[f + '_c'] = 1.0; PASSES[f + '_c'] = 3.0
for f in OTHER: OLD[f + '_c'] = 1.0; PASSES[f + '_c'] = 2.0
NEW = dict(msol16o_gsm=2.0, msol16o_sol=2.0, cs15_howto=1.0, cs15_cf=1.0, cs15_facts=1.0, cs15_story=1.0, code_he=1.0, code15_inst=2.0, code15_comp=2.0,
           obqa15_arcsci=2.0, obqa15_qasc=2.0)
env = open(src).read()
m = re.search(r'KF_MIX="(.*?)"', env); old = {k: float(v) for k, v in (x.split('=') for x in m.group(1).split(','))}
tot = sum(old.values()); old = {k: v / tot for k, v in old.items()}
miss = [d for d in PASSES if d not in old] + [d for d in NEW if d not in sizes]; assert not miss, f'missing: {miss}'
assert not [d for d in NEW if d in old], 'a NEW domain is already in the stable mix'
new = {d: p * (old[d] * T4 / OLD[d]) / T5 for d, p in PASSES.items()}          # tokens of the set = its v4 share x T4 / its v4 passes
new.update({d: p * sizes[d] / T5 for d, p in NEW.items()})
S = sum(new.values()); rest = {d: v for d, v in old.items() if d not in new}; R = sum(rest.values())
mix = {d: v / R * (1 - S) for d, v in rest.items()}; mix.update(new)
assert abs(sum(mix.values()) - 1) < 1e-9
line = ','.join(f'{d}={w:.6f}' for d, w in mix.items())
out = env.replace(m.group(0), f'KF_MIX="{line}"', 1)
out = f'# v5 of mix7b65.env, written by mix_v5.py for a start at step {start} (its docstring lists every change)\n' + out.split('\n', 1)[1]
open(dst, 'w').write(out)
before = sum(old.get(d, 0) for d in new)
print(f'{len(new)} domains changed: {100 * before:.3f}% -> {100 * S:.3f}% of the stable mix; the other {len(rest)} domains scaled by {(1 - S) / R:.4f}')
for d in sorted(new, key=lambda d: -new[d]): print(f'  {d:26s} {100 * old.get(d, 0):.4f}% -> {100 * new[d]:.4f}%')
