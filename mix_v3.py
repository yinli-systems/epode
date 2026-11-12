"""mix7b65.env -> mix7b65_v3.env: the stable mix used from step 14500 (2026-11-12).

Two inputs: the answer-letter bias found in the step-14500 item analysis (fc_mmlu / sci_mmlu keys B 48% / 37%, nearly all
4 options) and the sample audit of every domain (reports/audit20/, ~14 random documents per domain, score 1-5).

  bias     fc_mmlu  -> fc_mmlu_bal  (mcq_fix19.py, MCQ19_BORROW=0: keys uniform, 2-4 options, no question about a missing
                                     passage, one question per document)
           sci_mmlu -> sci_mmlu_bal (mcq_fix19.py: keys uniform, 2-10 options)
           + b18_mcq4, b18_mcq10, b17_mmlupro_style: human-written exam questions with 4 / 10 / 6-8 options, keys uniform
  dropped  stem_crawl (score 1: scraped Q&A pages, an imageboard thread with slurs), sci_mmlu_cf (score 1: wrong answers)
  reduced  score-2 domains: dclm16f, sci_pdf, cosmo13, crane_code, stack_edu_top, finemath13, infimath13, swallow_math_qa,
           nccmath16, fc_mmlu_bal, fc_mmlu_cf, synth_qa, flan, zh_edu, edu_zh, fwedu13 (slightly)
  raised   score-3/4 domains with room left under the 4-epoch cap: dclm13, wiki13, pes2o16, se16, code, crane_math, msol16_r1
The decay mix only gets the two renames here; its own review comes before step 76800.
usage: mix_v3.py mix7b65.env mix7b65_v3.env"""
import re, sys
src, dst = sys.argv[1:3]
STABLE = dict(fwedu13=.085, dclm13=.095, dclm16f=.10, wiki13=.07, sci_pdf=.035, pes2o16=.075, se16=.028, cosmo13=.004, crane_code=.04,
              stack_edu_top=.035, code=.045, finemath13=.03, infimath13=.02, crane_math=.045, swallow_math_qa=.0075, nccmath16=.01,
              fc_mmlu_bal=.003, fc_mmlu_cf=.003, wiki_rcqa=.015, synth_qa=.012, flan=.007, zh_edu=.015, edu_zh=.008, msol16_r1=.0075)
DROP = ('stem_crawl', 'sci_mmlu_cf')
ADD = dict(b18_mcq4=.0004, b18_mcq10=.0002, b17_mmlupro_style=.0003)


def edit(line, stable):
    order = [x.split('=')[0] for x in line.split(',')]; kv = {k: float(v) for k, v in (x.split('=') for x in line.split(','))}
    for a, b in (('fc_mmlu', 'fc_mmlu_bal'), ('sci_mmlu', 'sci_mmlu_bal')):
        order[order.index(a)] = b; kv[b] = kv.pop(a)
    if stable:
        for k, v in STABLE.items(): assert k in kv, k; kv[k] = v
        for k in DROP: order.remove(k); del kv[k]
        for k, v in ADD.items(): order.append(k); kv[k] = v
    return ','.join(f'{k}={kv[k]:.5f}' for k in order)


out = ['# v3 of mix7b65.env, written by mix_v3.py (its docstring lists every change and why); stable mix from step 14500']
for l in open(src).read().split('\n'):
    m = re.match(r'(KF_MIX|KF_DECAY_MIX)="(.*)"$', l)
    out.append('%s="%s"' % (m.group(1), edit(m.group(2), m.group(1) == 'KF_MIX')) if m else l)
open(dst, 'w').write('\n'.join(out))
