"""mix7b65_v4.env -> mix7b65_v5.env (proposal of 2026-11-13, NOT deployed; needs approval and the pre-checks
listed in reports/mix_v5_proposal.md). Targets the weaknesses measured at step 16500 and the layout mismatches found
against the installed task definitions. Only weights and links change; every set is already built and decontaminated.

Why passes: mix v4 gives every benchmark-format set ONE pass spread over steps 15500-76800, so by step 16500 the model
had seen 1.6% of each (about 400 ten-option questions), always in the same option order.

  A  position and layout   every lettered format set keeps its cleaned version at 1 pass and gets its re-shuffled versions
                           (<set>_c2, _c3, _c4: fmt_versions22.sh) at 1 pass each; the MMLU-Pro-layout ten-option sets
                           (<set>_p1, _p2: mcq_pad22.py version 4) at 1 pass each; unlettered format sets 1 -> 2 or 3 passes
  B  reasoning             drill22 (computed drills) 2 passes, gsmx19 1.5 -> 4,
                           gsmmeta19 1 -> 2, mathshort19 1 -> 3, logic20 1.5 -> 3, msol16o_gsm / _sol 2 passes
  C  frontier layouts      b18_lcb (LiveCodeBench layout) 1 pass; the BBEH, HLE, SimpleQA and AIME layout sets failed the sample read
  D  code                  code_he (docstring -> function) and code15_comp (contest problem -> solution) 1 pass; the commonsense
                           sets cs15_* and code15_inst failed the sample read
  E  knowledge             textbook19 1.5 -> 3, tbr19 0.5 -> 1.5, medtext19 1 -> 2, wikisimple19 2 -> 3 passes
  F  dialogue, instruction talk20 2 -> 3 passes, tulu_sft share x 2
Not included: cs15_mc (gold E in 4.2%), b17_boolq (not balanced), mcq10_19 (about 5% wrong keys), code15_mbpp (to check
against MBPP+), exec19 (to rebuild; its pod is gone), fc_mmlu / sci_mmlu padding (model-written, unsound questions).
Never: omr_reason, math15_r1, tiny_math, sci15_qa, sci15_sol, dmath16 (26-68% wrong in the audit).
The 4-pass cap over the whole run holds: none of these sets is in the decay mix except cs15_* and code_* (1 pass there).

usage: mix_v5.py mix7b65_v4.env mix7b65_v5.env START_STEP SIZES.json
       SIZES: per-worker tokens on this pod of every domain that is new in the stable mix (NEW below)"""
import json, re, sys
src, dst, start, sizes = sys.argv[1], sys.argv[2], int(sys.argv[3]), json.load(open(sys.argv[4]))
T4 = (76800 - 15500) * 1048576; T5 = (76800 - start) * 1048576
LETTERED = dict(b17_mmlupro_style=4, b18_mcq10=4, b18_mcq4=3, b17_mmlu_aux=3, b17_medmcqa=3, b17_medqa=3, b17_aqua=3, b17_logic_mc=3, b17_race=3)   # versions incl. _c
PADDED = ['b18_mcq4', 'b17_medmcqa', 'b17_medqa', 'b17_logic_mc', 'b17_aqua', 'b17_mmlu_aux', 'b17_race', 'b18_mcq10']
UNLETTERED3 = ['b17_hellaswag', 'b17_piqa', 'b17_winogrande', 'b17_csqa', 'b17_arc', 'b18_arc', 'b17_qasc', 'b17_siqa', 'b17_gsm8k', 'b17c_gsm8k_cot',
               'b17c_gsm8k_native', 'b17_math', 'b17c_math_minerva', 'b17_cot_ecqa', 'b17_cot_strategyqa']
UNLETTERED2 = ['b17_sciq', 'b17_triviaqa', 'b17c_triviaqa', 'b17_nq', 'b17c_nq', 'b17_squad', 'b17_drop', 'b17c_drop', 'b17_coqa']
OLD = dict(gsmx19_native=1.5, gsmx19_cot=1.5, gsmmeta19=1.0, mathshort19_minerva=1.0, mathshort19_plain=1.0, logic20=1.5,
           textbook19=1.5, tbr19=0.5, medtext19=1.0, wikisimple19=2.0, talk20=2.0)                              # passes in v4
PASSES = dict(gsmx19_native=4.0, gsmx19_cot=4.0, gsmmeta19=2.0, mathshort19_minerva=3.0, mathshort19_plain=3.0, logic20=3.0,
              textbook19=3.0, tbr19=1.5, medtext19=2.0, wikisimple19=3.0, talk20=3.0)
for f in UNLETTERED3: OLD[f + '_c'] = 1.0; PASSES[f + '_c'] = 3.0
for f in UNLETTERED2: OLD[f + '_c'] = 1.0; PASSES[f + '_c'] = 2.0
NEW = dict(drill22=2.0, msol16o_gsm=2.0, msol16o_sol=1.0, b18_lcb=1.0, code_he=1.0, code15_comp=1.0)
# Left out after the sample read of 2026-11-13 (14-30 documents each): cs15_story (17 of 24 not coherent), cs15_facts (17 of 24
# wrong or garbled), cs15_howto (generator residue, 5 of 14 with a wrong statement), cs15_cf (3 of 24 wrong), code15_inst
# (5 of 14 with a bug), b18_bbeh (2 of 21 keys wrong), b18_hle_exact (6 of 42 answers wrong), b18_hle_mc (about a fifth
# wrong or not unique), b18_simpleqa (stale facts), b18_comp_math (6 of 14 with an invalid proof or step).
for f, k in LETTERED.items():
    for v in range(2, k + 1): NEW[f'{f}_c{v}'] = 1.0
for f in PADDED: NEW[f + '_p1'] = 1.0; NEW[f + '_p2'] = 1.0
SCALE = dict(tulu_sft=2.0)                                                                                      # share multiplied
env = open(src).read()
m = re.search(r'KF_MIX="(.*?)"', env); old = {k: float(v) for k, v in (x.split('=') for x in m.group(1).split(','))}
tot = sum(old.values()); old = {k: v / tot for k, v in old.items()}
miss = [d for d in PASSES if d not in old] + [d for d in NEW if d not in sizes]; assert not miss, f'missing: {miss}'
assert not [d for d in NEW if d in old], 'a NEW domain is already in the stable mix'
new = {d: p * (old[d] * T4 / OLD[d]) / T5 for d, p in PASSES.items()}          # tokens of the set = its v4 share x T4 / its v4 passes
new.update({d: p * sizes[d] / T5 for d, p in NEW.items()})
new.update({d: old[d] * k for d, k in SCALE.items()})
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
