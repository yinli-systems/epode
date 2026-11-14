"""verify haiku-written GSM variants: program == answer, every written equation re-computes, add_condition changes the
answer and has more computations than needed before, related_distractor keeps the gold answer and never uses the
distractor's numbers, no self-correction text."""
import json, re, sys, glob, collections
src = open(sys.argv[1]).read(); ns = {'re': re}
exec(src[src.index('def _val(e):'):src.index('class HeldIdx')], ns)
arith, SELF = ns['arith'], ns['SELFCORR']
seeds = {json.loads(l)['seed_id']: json.loads(l) for l in open(sys.argv[2])}
def eqnums(sol):
    out = set()
    for line in re.split(r'[\n]|(?<=[a-z])\.\s', sol.replace(',', '').replace('$', '')):
        parts = line.split('=')
        for j in range(len(parts) - 1):
            l = re.findall(r'[\d.()+\-*/ x]+$', parts[j]); r = re.match(r'\s*([\d.()+\-*/ x]+)', parts[j + 1])
            for seg in (l[0] if l else '', r.group(1) if r else ''):
                out.update(float(x) for x in re.findall(r'\d+(?:\.\d+)?', seg))
    return out
def nums(s): return [float(x.replace(',', '')) for x in re.findall(r'\d[\d,]*\.?\d*', s) if x.replace(',', '').replace('.', '').isdigit()]
c = collections.Counter(); keep = []; bad = collections.defaultdict(list)
for f in sys.argv[3:]:
    for line in open(f):
        line = line.strip()
        if not line: continue
        try: r = json.loads(line)
        except Exception: c['bad_json'] += 1; continue
        t = r.get('type'); c['in_' + str(t)] += 1; sd = seeds.get(r.get('seed_id'))
        why = None
        try: pv = float(eval(r['program'], {'__builtins__': {}}))
        except Exception: pv = None
        try: av = float(str(r['answer']).replace(',', ''))
        except Exception: av = None
        tot, nbad = arith(r['solution'])
        if av is None or pv is None: why = 'unparseable'
        elif abs(pv - av) > 1e-6 * max(1, abs(av)): why = 'program_ne_answer'
        elif nbad: why = 'arith_error'
        elif tot < 2: why = 'too_few_written_steps'
        elif SELF.search(r['solution']): why = 'self_correction'
        elif t in ('add_condition', 'add_two_conditions') and abs(av - float(sd['answer'])) < 1e-9: why = 'answer_unchanged'
        elif t == 'add_two_conditions' and tot < 3: why = 'too_few_steps_for_two_conditions'
        elif t in ('related_distractor', 'tempting_distractor'):
            if abs(av - float(sd['answer'])) > 1e-9: why = 'distractor_changed_answer'
            else:
                extra = set(nums(r['question'])) - set(nums(sd['question']))
                used = eqnums(r['solution'])
                if not extra: why = 'no_distractor_number'
                elif extra & used: why = 'distractor_number_used'
        if why: c['drop_' + why] += 1; bad[why].append(r); continue
        c['keep_' + t] += 1; keep.append(r)
print(json.dumps(c, indent=0))
json.dump(keep, open(sys.argv[2].replace('seeds', 'kept').replace('.jsonl', '.json'), 'w'), indent=0)
for k, v in bad.items(): print('EX', k, '|', v[0]['question'][:200], '|', v[0]['solution'][:200].replace('\n', ' '), '| ans', v[0]['answer'], '| prog', v[0]['program'])
