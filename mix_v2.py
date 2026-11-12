"""mix7b65.env -> mix7b65_v2.env (2026-11-12, used from step 14500).
  fc_mmlu  -> fc_mmlu_bal   (mcq_fix19.py: uniform answer letters, 2-10 options, questions about a missing passage dropped), weight halved
  sci_mmlu -> sci_mmlu_bal  (same tool), same weight
  the freed 1% of the stable mix: msol16_r1 0.5% -> 1.0% (verified multi-step math solutions), cs15_mc 0.08% (commonsense
  multiple choice, 2-8 options, already uniform), wiki13 +0.32%
The decay mix only gets the two renames. usage: mix_v2.py mix7b65.env mix7b65_v2.env"""
import re, sys
src, dst = sys.argv[1:3]


def edit(line, stable):
    order = [x.split('=')[0] for x in line.split(',')]; kv = dict(x.split('=') for x in line.split(','))
    def ren(a, b, w=None):
        order[order.index(a)] = b; kv[b] = w or kv[a]; del kv[a]
    ren('fc_mmlu', 'fc_mmlu_bal', '0.01001' if stable else None); ren('sci_mmlu', 'sci_mmlu_bal')
    if stable:
        kv['msol16_r1'] = '0.01001'; kv['wiki13'] = '0.05827'; order.append('cs15_mc'); kv['cs15_mc'] = '0.00080'
    return ','.join(f'{k}={kv[k]}' for k in order)


out = ['# v2 of mix7b65.env, written by mix_v2.py (see its docstring for the changes); used from step 14500']
for l in open(src).read().split('\n'):
    m = re.match(r'(KF_MIX|KF_DECAY_MIX)="(.*)"$', l)
    out.append('%s="%s"' % (m.group(1), edit(m.group(2), m.group(1) == 'KF_MIX')) if m else l)
open(dst, 'w').write('\n'.join(out))
