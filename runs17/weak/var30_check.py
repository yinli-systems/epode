"""verify haiku-written GSM variants (no manual reading needed for the bulk): program == answer, every written equation re-computes, add_condition changes the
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
c = collections.Counter(); keep = []; bad = collections.defaultdict(list); seenq = set()
CONST = {0.5, 0.25, 0.75, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 24, 30, 31, 52, 60, 100, 365, 1000}
WORDNUM = {'twice': 2, 'double': 2, 'half': 0.5, 'third': 3, 'quarter': 4, 'dozen': 12, 'triple': 3, 'thrice': 3,
           'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
           'eleven': 11, 'twelve': 12, 'fifteen': 15, 'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50, 'hundred': 100}
def qnums(q):
    v = set(nums(q))
    for w, n in WORDNUM.items():
        if re.search(r'\b' + w + r's?\b', q.lower()): v.add(float(n))
    for a, b in re.findall(r'(\d+)\s*/\s*(\d+)', q): v.add(float(a) / float(b))
    return v
def last_eq_value(sol):
    vals = []
    for line in re.split(r'[\n]|(?<=[a-z])\.\s', sol.replace(',', '').replace('$', '')):
        for m in re.finditer(r'=\s*(-?\d+(?:\.\d+)?)', line): vals.append(float(m.group(1)))
    return vals[-1] if vals else None
def words(s): return re.findall(r"[a-z0-9']+", s.lower())
for f in sys.argv[3:]:
    for line in open(f):
        line = line.strip()
        if not line: continue
        try: r = json.loads(line)
        except Exception: c['bad_json'] += 1; continue
        t = r.get('type'); c['in_' + str(t)] += 1; sd = seeds.get(r.get('seed_id'))
        why = None
        dev = [0.0]
        def _round(x, n=0):
            y = round(x, n); dev[0] = max(dev[0], abs(x - y)); return y
        try: pv = float(eval(r['program'], {'__builtins__': {}}, {'round': _round, 'int': int, 'abs': abs, 'min': min, 'max': max}))
        except Exception: pv = None
        if pv is not None and dev[0] > 0.01: why_round = True
        else: why_round = False
        try: av = float(str(r['answer']).replace(',', ''))
        except Exception: av = None
        tot, nbad = arith(r['solution'])
        if av is None or pv is None: why = 'unparseable'
        elif why_round: why = 'program_rounds_a_non_integer'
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
        if not why:
            qn = qnums(r['question'])
            pn = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', r['program'])]
            if any(x not in qn and x not in CONST and not any(abs(x - y) < 1e-9 for y in qn) for x in pn): why = 'program_number_not_in_question'
            elif (lv := last_eq_value(r['solution'])) is None or abs(lv - av) > 0.011 * max(1, abs(av)): why = 'final_equation_ne_answer'
            elif t in ('add_condition', 'add_two_conditions'):
                sn = set(nums(sd['question']))
                if sn and len(sn & set(nums(r['question']))) < 0.6 * len(sn): why = 'story_numbers_lost'
            elif t in ('related_distractor', 'tempting_distractor'):
                import difflib
                sw, vw = words(sd['question']), words(r['question'])
                m = sum(b.size for b in difflib.SequenceMatcher(None, sw, vw, autojunk=False).get_matching_blocks())
                if m < 0.9 * len(sw): why = 'seed_text_changed'
                elif len(vw) - len(sw) > 45: why = 'distractor_too_long'
        if not why:
            k = ' '.join(words(r['question']))
            if k in seenq: why = 'duplicate'
            seenq.add(k)
        if why: c['drop_' + why] += 1; bad[why].append(r); continue
        c['keep_' + t] += 1; keep.append(r)
print(json.dumps(c, indent=0))
json.dump(keep, open(sys.argv[2].replace('seeds', 'kept').replace('.jsonl', '.json'), 'w'), indent=0)
print('KEPT', len(keep))
for k, v in bad.items(): print('EX', k, '|', v[0]['question'][:200], '|', v[0]['solution'][:200].replace('\n', ' '), '| ans', v[0]['answer'], '| prog', v[0]['program'])
