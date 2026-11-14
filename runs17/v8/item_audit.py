"""Per-item overfitting / memorization signs in one fulleval result directory (2026-11-14). CPU only.
  multiple choice (avg8 tasks, MMLU): accuracy, gold vs predicted answer-position distribution (position bias),
      share of items decided by a huge margin (raw log-likelihood gap > 8 nats), acc vs acc_norm
  GSM8K: how much of the reference solution the output reproduces (8-word n-grams, calculator annotations removed),
      calculator-annotation style "<<a*b=c>>" (GSM8K train-solution format) in outputs, correct final answers whose
      number never appears in the model's own reasoning before the final sentence (answer without support)
  HumanEval: similarity of the generated body to the canonical solution (whitespace and comments removed)
usage: item_audit.py RESULT_DIR [label]"""
import collections, difflib, glob, json, re, statistics as st, sys
D = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else D
rows = lambda pat: [json.loads(l) for p in sorted(glob.glob(f'{D}/{pat}')) for l in open(p)]
print(f'===== {label}')
# ---------- multiple choice
mc = rows('avg8/*.samples.jsonl') + rows('mmlu/*.samples.jsonl')
by = collections.defaultdict(list)
for x in mc:
    if x.get('filter', 'none') != 'none': continue
    t = x['task']; t = 'mmlu (57 subjects)' if t.startswith('mmlu') else t
    by[t].append(x)
for t, xs in sorted(by.items()):
    gold, pred, big, accn, acc = collections.Counter(), collections.Counter(), 0, [], []
    for x in xs:
        try: ll = [float(v[0]) for v in json.loads(x['resps'])]
        except Exception: continue
        g = int(x['target']) if str(x['target']).lstrip('-').isdigit() else None
        if g is None or g >= len(ll): continue
        p = max(range(len(ll)), key=ll.__getitem__); gold[g] += 1; pred[p] += 1
        other = max(v for i, v in enumerate(ll) if i != g) if len(ll) > 1 else ll[0]
        big += (ll[g] - other) > 8
        acc.append(float(x.get('acc', 0))); accn.append(float(x.get('acc_norm', x.get('acc', 0))))
    n = sum(gold.values())
    if not n: continue
    k = max(len(gold), len(pred))
    gd = ' '.join(f'{100 * gold[i] / n:.0f}' for i in range(k)); pd = ' '.join(f'{100 * pred[i] / n:.0f}' for i in range(k))
    print(f'{t:20s} n={n:5d} acc {100 * st.mean(acc):5.1f} acc_norm {100 * st.mean(accn):5.1f} | gold position % [{gd}] predicted (raw) % [{pd}] | margin>8 nats {100 * big / n:4.1f}%')
# ---------- GSM8K
g = [x for x in rows('gen/gsm8k*.samples.jsonl') if x.get('filter') == 'strict-match']
if g:
    def words(s): return re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?|[=+\-*/$%]", s.lower())
    def grams(w, n=8): return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    ov_c, ov_w, calc, unsup, ok = [], [], 0, 0, 0
    for x in g:
        doc = json.loads(x['doc']); gold = re.sub(r'<<[^>]*>>', '', doc['answer'].split('####')[0])
        out = json.loads(x['resps'])[0][0] if x['resps'].startswith('[[') else x['resps']
        out1 = out.split('\n\nQ:')[0]
        gg = grams(words(gold)); o = len(gg & grams(words(out1))) / max(1, len(gg))
        c = float(x['exact_match']) > 0; ok += c
        (ov_c if c else ov_w).append(o); calc += '<<' in out1
        if c:
            body = re.split(r'[Tt]he answer is', out1)[0]
            if x['target'].replace(',', '') not in body.replace(',', ''): unsup += 1
    n = len(g); allov = ov_c + ov_w
    print(f'gsm8k_cot            n={n} acc {100 * ok / n:.1f} | reference-solution 8-gram overlap: mean {100 * st.mean(allov):.1f}%, '
          f'>50% in {100 * sum(o > 0.5 for o in allov) / n:.1f}% of items, >80% in {100 * sum(o > 0.8 for o in allov) / n:.1f}% '
          f'(correct {100 * st.mean(ov_c):.1f}% vs wrong {100 * st.mean(ov_w) if ov_w else 0:.1f}%) | "<<calc>>" style {100 * calc / n:.1f}% | '
          f'correct but answer absent from own reasoning {unsup} of {ok}')
# ---------- HumanEval
h = rows('gen/humaneval*.samples.jsonl')
if h:
    norm = lambda s: re.sub(r'\s+', '', re.sub(r'#[^\n]*', '', s))
    sims, ok = [], 0
    for x in h:
        doc = json.loads(x['doc']); out = json.loads(x['resps'])[0][0]
        sims.append(difflib.SequenceMatcher(None, norm(out)[:1500], norm(doc.get('canonical_solution', ''))[:1500]).ratio())
        ok += float(x.get('pass@1', 0)) > 0
    n = len(h)
    print(f'humaneval            n={n} pass@1 {100 * ok / n:.1f} | similarity to canonical: median {st.median(sims):.2f}, '
          f'>0.9 in {sum(s > 0.9 for s in sims)} items, exact {sum(s > 0.995 for s in sims)} items')
