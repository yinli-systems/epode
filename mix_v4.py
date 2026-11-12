"""mix7b65_v3.env -> mix7b65_v4.env (2026-11-12): the stable mix from step 15500.

New domains get a share from a target number of passes over THIS worker's half during the rest of the stable phase
(steps 15500-76800, 61,300 steps x 1,048,576 tokens = 64.3B tokens per worker): share = passes x tokens / 64.3B.
Passes stay low here because the same data comes back in the decay and mid-training phases (4-pass cap over the run).

  v19 (build19.py, verified): Wikipedia leads and Simple Wikipedia, textbook question/worked answer, medical textbooks,
      short verified math solutions in two layouts, GSM8K-train variants with every step re-checked, arithmetic lines.
      Not used yet: mcq10_19 / mcq10cot_19 (review 19 found wrong keys in about 5% of a sample).
  v20 (build20.py, reviewed three times): DailyDialog + DialogSum, NPR interviews, ProofWriter / FOLIO / MNLI with balanced
      labels, English-Chinese human translations, SQuAD 2.0 answerable / unanswerable 50/50, cleaned Chinese Wikipedia,
      Chinese exam multiple choice (C-Eval / CMMLU layout, uniform keys), CHID / CLUEWSC.
      Not used: chat20 (factual errors), zhqa20 / zhtalk20 (failed review).
  benchmark formats (train splits, decontaminated again with decon_clean20.py, keys made uniform with mcq_fix19 / 20),
      one pass each, named <set>_c. They replace b17_mmlupro_style, b18_mcq4, b18_mcq10 of v3.
  dropped: cosmo13 (synthetic textbook text, 4 of 14 sampled documents with invented or wrong content).
The decay mix is unchanged (its review comes before step 76800).
usage: mix_v4.py mix7b65_v3.env mix7b65_v4.env SIZES.json   (SIZES: per-worker tokens of each new domain on this pod)"""
import json, re, sys
src, dst, sizes = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))
T = (76800 - 15500) * 1048576
PASSES = dict(wikilead19=2.0, wikisimple19=2.0, textbook19=1.5, medtext19=1.0, tbr19=0.5, mathshort19_minerva=1.0, mathshort19_plain=1.0,
              gsmx19_native=1.5, gsmx19_cot=1.5, gsmmeta19=1.0, arith19=1.0,
              dialog20=3.0, talk20=2.0, logic20=1.5, para20=2.0, ground20=1.5, zhwiki20=1.5, zhexam20=1.5, zhclue20=1.0)
FORMAT = ['b17_hellaswag', 'b17_piqa', 'b17_winogrande', 'b17_arc', 'b18_arc', 'b17_csqa', 'b17_sciq', 'b17_siqa', 'b17_qasc', 'b17_triviaqa',
          'b17c_triviaqa', 'b17_nq', 'b17c_nq', 'b17_squad', 'b17_drop', 'b17c_drop', 'b17_gsm8k', 'b17c_gsm8k_cot', 'b17c_gsm8k_native', 'b17_math',
          'b17c_math_minerva', 'b17_cot_ecqa', 'b17_cot_strategyqa', 'b17_coqa', 'b17_race', 'b17_mmlu_aux', 'b17_medmcqa', 'b17_medqa', 'b17_aqua',
          'b17_logic_mc', 'b17_mmlupro_style', 'b18_mcq4', 'b18_mcq10']
for f in FORMAT: PASSES[f + '_c'] = 1.0
DROP = ('cosmo13', 'b17_mmlupro_style', 'b18_mcq4', 'b18_mcq10')
new = {d: p * sizes[d] / T for d, p in PASSES.items()}
S = sum(new.values())
env = open(src).read()
m = re.search(r'KF_MIX="(.*?)"', env); old = dict(x.split('=') for x in m.group(1).split(','))
for d in DROP: old.pop(d, None)
tot = sum(float(v) for v in old.values())
mix = {d: float(v) / tot * (1 - S) for d, v in old.items()}; mix.update(new)
line = ','.join(f'{d}={w:.6f}' for d, w in mix.items())
out = env.replace(m.group(0), f'KF_MIX="{line}"', 1)
out = '# v4 of mix7b65.env, written by mix_v4.py (its docstring lists every change); stable mix from step 15500\n' + out.split('\n', 1)[1]
open(dst, 'w').write(out)
print(f'new domains: {len(new)}, their share {100 * S:.2f}% of the stable mix; old domains scaled by {1 - S:.4f}')
for d in sorted(new, key=lambda d: -new[d]): print(f'  {d:24s} {100 * new[d]:.4f}%  {PASSES[d]:.1f} passes over {sizes[d] / 1e6:.1f}M tokens')
