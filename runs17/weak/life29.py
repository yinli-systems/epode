#!/usr/bin/env python3
"""life29: everyday / lifestyle web text for the HellaSwag-PIQA gap (reports/weakness_saga7b_27000.md), 2026-11-14.
Source: WebOrganizer/Corpus-200B (DCLM 1b-1x pool, RefinedWeb filters + BFF dedup, annotated with WebOrganizer topic and
format classifiers, DCLM-fasttext and FineWeb-Edu scores).  Our web data (FineWeb-Edu, DCLM top 10%) keeps 0.5-8% of
these topics; this slice selects them by topic, not by an "educational" or ELI5 quality score.
Selection per document:
  topic  Fashion & Beauty, Food & Dining, Home & Hobbies, Social Life, Sports & Fitness, Travel, Transportation
  format Tutorial, Personal Blog, Knowledge Article, Nonfiction Writing, Q&A Forum, FAQ, Listicle, Creative Writing,
         Audio Transcript (product pages, ads, listings, comments, reviews, org pages, legal, truncated: out)
  quality DCLM-fasttext percentile within the topic (shards 100-139, life29_thr.json): Tutorial >= 75th, Personal Blog and
         Listicle >= 90th, the other formats >= 65th; Creative Writing out; Health out (15-17% of FineWeb-Edu already; 4 of 8
         bad in audit 3); page language en >= 0.9
  cleaning (pilot audit of 61 docs: 18% bad, mostly site chrome, comment threads, promo) line rules for comment widgets,
         navigation, bylines, dates, captions, short headings, repeated lines; the text after a comment-section or
         related-posts marker (past 30% of the page) is cut; >= 1,500 chars after cleaning; promo / adult / non-Latin /
         doubled-word (spun) / local-service SEO / keyword-stuffed (a content 3-gram 4+ times in <= 1,200 words) /
         pseudoscience documents dropped; Sports & Fitness only as Tutorial / Q&A / FAQ / Transcript / top blogs.
         Audits (haiku, rubric good/minor/bad): pilot1 61 docs 18% bad, pilot2 53 docs 9%, pilot3 106 docs 22% (tutorial
         SEO 16 of 48), pilot4 176 docs 9.1% bad (64 good / 96 minor / 16 bad)
  rules  URL host not wikihow (HellaSwag source) and not a known essay-mill / content farm
  decon  data19 Decon (decon65 + decon18) and strict29 (HellaSwag val+test, PIQA, WinoGrande, BoolQ, OBQA, ARC, SciQ;
         >= 2 shared 13-grams)
Documents go to worker 0 or 1 by the parity of their text hash.
usage: KF19_ROOT=<dir> life29.py <first_shard> <last_shard_exclusive> <step> <offset>"""
import os, sys, json, re, hashlib, subprocess, time, collections, numpy as np
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('RAYON_NUM_THREADS', '1')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
sys.path.insert(0, '/opt/keyframe-v12-20261106'); sys.path.insert(0, '/opt/t18/weak')
import data19 as D
from strict29 import Strict
from huggingface_hub import hf_hub_download
REPO = 'WebOrganizer/Corpus-200B'
TOP = {8, 10, 14, 7, 21, 23, 22}            # Health out: 15-17% of FineWeb-Edu already, 50% bad in audit 3
GEN = [7, 11, 17, 5, 21]                  # knowledge, nonfiction, Q&A, FAQ, transcript; blog + listicle stricter; creative out
THR = {int(k): v for k, v in json.load(open('/opt/t18/weak/life29_thr.json')).items()}
def select(T, F, Dq):
    sel = np.zeros(len(T), bool)
    for t in TOP:
        q = THR[t]; m = T == t
        gen = [17, 5, 21] if t == 21 else GEN          # Sports: no news columns / knowledge articles (audit 4: game recaps)
        sel |= m & (((F == 22) & (Dq >= q['q75'])) | (np.isin(F, gen) & (Dq >= q['q65'])) | (np.isin(F, [15, 9]) & (Dq >= q['q90'])))
    return sel
BAD_HOST = re.compile(r'(?i)wikihow|ehow\.com|answers\.com|studymode|ukessays|bartleby|123helpme|antiessays|essaypedia|'
                      r'gradesaver|coursehero|chegg|scribd|brainly|quizlet|studocu|essay')
BOIL = re.compile(r"(?i)(©|copyright|all rights reserved|click here|subscribe|sign up|log ?in\b|log ?out\b|share this|follow us|"
                  r"related (articles|posts|stories)|read more|learn more|advertis|cookie|privacy policy|terms of (use|service)|"
                  r"^source:|^photo:|^image:|^credit:|^tags?:|^#\w|pin it|tweet|facebook|instagram|newsletter|affiliate|"
                  r"you are commenting using|connecting to %s|bloggers like this|wordpress\.com|notify me of|your email address|"
                  r"required fields are marked|skip to (main )?content|posted (on|in|by)\b|^by [A-Z]|reading time|translate »|"
                  r"^(home|menu|search)\b ?[/|»>]|monthly archives|browse the site|collapse bottom bar|last updated|"
                  r"were these instructions helpful|help other customers|in stock$|add to (cart|basket)|buy now|free shipping|"
                  r"^\w+day,? \w+ \d{1,2},? \d{4}|^\d{1,2}:\d{2} ?[ap]m$|screen ?shot|\.(jpe?g|png|gif)\b|^(download|transcript)$|"
                  r"^\d+ (likes?|shares?|views?)$|^(previous|next) (post|article|entry)|^posts? tagged|looking for something|trending|"
                  r"^tag archives|showing posts with label|sharing is caring|^photo credit|^updated:|^more stories|^user menu|"
                  r"^get all the latest|this article is also available|^added:|^originally posted|alt text|^image:|headline animator)")
CUT = re.compile(r"(?i)^(leave a (comment|reply)|\d+ (comments?|responses?|replies)|post a comment|no comments:?|comments?:?|"
                 r"responses?:?|reply|related( posts| articles| reading)?:?|you may also like|you might also like|share this:?|"
                 r"like this:?|recent (reviews|posts|comments):?|about the author|more from|leave your comment|\d+ thoughts? on\b.*|"
                 r"share\s*\|\s*improve this (question|answer).*|up ?vote \d+.*|\d+ (answers?|replies)\s*$)$")
PROMO = re.compile(r"(?i)(call us|contact us|for sale|on sale|discount|coupon|promo code|% off|order now|shop now|"
                   r"free (trial|quote|consultation)|request a quote|\$\d|best price|lowest price|click to buy|book (now|online|here|today)|"
                   r"verified partner|schedule (an|your) appointment|call today|find it here|check (it|them) out here)")
DOUBLE = re.compile(r"(?i)\b([a-z]{3,})\s+\1\b")
LOCAL = re.compile(r"(?i)(near me|free (estimate|inspection)|licensed and insured|call (us )?(today|now)|our (team|technicians|experts|"
                   r"company|clinic|staff) (is|are|will|can|offer)|we (offer|provide|specialize)|serving (the )?[A-Z][a-z]+|"
                   r"\b(in|near) [A-Z][a-z]+,? (TX|CA|FL|NY|AZ|GA|NC|OH|IL|PA|WA|CO|NV|NJ|VA|MI|TN|MA|OR)\b)")
PSEUDO = re.compile(r"(?i)\b(numerolog\w+|astrolog\w+|horoscope|zodiac sign|tarot|psychic reading|law of attraction|chakras?|"
                    r"reiki|doterra|young living|detox (tea|cleanse)|bioenergy)\b")
STOPW = set('the a an of in on at to for by with from and or is are was were be been it its this that as you your our we they '
            'their he she his her i my me can will would should could not no do does did has have had so if but than then'.split())
def stuffed(t):
    w = re.findall(r"[a-z']+", t.lower())
    if len(w) > 1200: return False
    g = collections.Counter(tuple(w[i:i + 3]) for i in range(len(w) - 2) if sum(x not in STOPW for x in w[i:i + 3]) >= 2)
    return bool(g) and g.most_common(1)[0][1] >= 4
ADULT = re.compile(r"(?i)\b(porn\w*|orgasm\w*|nude|naked|erotic\w*|xxx|nsfw|escort|hookup|sexy|horny|fetish\w*|boobs?|dick|pussy)\b")
NONLATIN = re.compile(r"[^\x00-ɏ -⁯₠-⃏℀-⅏]")
def clean(t):
    lines = [l.rstrip() for l in t.split('\n')]
    n = len(lines); out = []; seen = set()
    for i, l in enumerate(lines):
        s = l.strip()
        if CUT.match(s) and i > 0.3 * n: break                  # comment threads / related-post lists: drop the rest
        if not s: out.append(''); continue
        if len(s) < 140 and BOIL.search(s): continue
        if i > 1 and len(s) < 25 and not s.endswith(('.', '!', '?', ':')) and not re.search(r'\d', s): continue
        key = s.lower()
        if len(s) < 200 and key in seen: continue                 # repeated captions / headings / lines
        seen.add(key); out.append(s)
    t = re.sub(r'\n{3,}', '\n\n', '\n'.join(out)).strip()
    ls = [l for l in t.split('\n') if l.strip()]
    if not ls: return None, 'empty'
    if not 1500 <= len(t) <= 40000: return None, 'length'
    letters = [c for c in t if c.isalpha()]
    if sum(c.isalpha() for c in t) / max(1, sum(not c.isspace() for c in t)) < 0.75: return None, 'alpha'
    if len(NONLATIN.findall(t)) > 0.01 * max(1, len(letters)): return None, 'nonlatin'
    if len(ADULT.findall(t)) >= 2: return None, 'adult'
    if len(PROMO.findall(t)) >= 3: return None, 'promo'
    if len(DOUBLE.findall(t)) >= 3: return None, 'spun'
    if len(LOCAL.findall(t)) >= 2: return None, 'local_seo'
    if PSEUDO.search(t): return None, 'pseudo'
    if stuffed(t): return None, 'stuffed'
    if sum(len(l) < 40 for l in ls) / len(ls) > 0.5: return None, 'menu'
    return t, None
def files(i):
    sh = f'CC_shard_{i:08d}_processed'; L = os.environ['KF19_ROOT'] + '/hf'
    g = lambda f: hf_hub_download(REPO, f, repo_type='dataset', local_dir=L)
    for k in range(30):                                     # HF answers 429 when too many anonymous requests: wait it out
        try:
            p = [g(f'domains_topics/{sh}__choice.npy'), g(f'domains_formats/{sh}__choice.npy'), g(f'scores_dclm-fasttext/{sh}.npy'), g(f'documents/{sh}.jsonl.zst')]
            return p
        except Exception as e:
            print('RETRY', i, repr(e)[:120], flush=True); time.sleep(min(120, 15 * (k + 1)))
    return None
def main():
    a, b, step, off = map(int, sys.argv[1:5])
    dec = D.Decon(); strict = Strict()
    class Both:
        def hits(self, encs): return dec.hits(encs) | strict.hits(encs)
    both = Both(); W = {}
    for k in (0, 1):
        w = D.Writer('life29', both); w.dir = f'{D.OUT}/w{k}/life29'; os.makedirs(w.dir, exist_ok=True); W[k] = w
    c = collections.Counter(); import random; rng = random.Random(a + off); samp = []
    stop = os.path.join(os.path.dirname(os.environ['KF19_ROOT']), 'STOP')   # touch <run dir>/STOP to end early, keeping output
    for i in range(a + off, b, step):
        if os.path.exists(stop): print('STOP file seen at shard', i, flush=True); break
        got = files(i)
        if got is None: c['download_failed'] += 1; continue
        pt, pf, pd, pdoc = got
        T, F, Dq = np.load(pt), np.load(pf), np.load(pd)
        sel = select(T, F, Dq)
        pr = subprocess.Popen(['zstd', '-dc', pdoc], stdout=subprocess.PIPE, text=True)
        for j, line in enumerate(pr.stdout):
            c['docs'] += 1
            if not sel[j]: continue
            c['selected'] += 1; d = json.loads(line)
            url = (d.get('metadata') or {}).get('WARC-Target-URI', '') or d.get('url', '')
            host = re.sub(r'^https?://', '', url).split('/')[0]
            if BAD_HOST.search(host): c['bad_host'] += 1; continue
            if (d.get('language_id_whole_page_fasttext') or {}).get('en', 0) < 0.9: c['lang'] += 1; continue
            t, why = clean(d['text'])
            if why: c[why] += 1; continue
            k = hashlib.md5(t.encode()).digest()[0] & 1; W[k].add(t); c['kept'] += 1
            if rng.random() < float(os.environ.get('LIFE29_SAMPLE', '0.0005')): samp.append(dict(url=url, topic=int(T[j]), fmt=int(F[j]), dclm=float(Dq[j]), text=t))
        pr.wait()
        for p in (pt, pf, pd, pdoc): os.remove(p)
        c['shards'] += 1
        if c['shards'] % 10 == 0: print('LIFE shard', i, json.dumps(c), time.strftime('%H:%M:%S'), flush=True)
        if c['shards'] % 50 == 0:
            for w in W.values(): w._flush(); w._part()             # write what is buffered, so an early stop keeps it
    out = {}
    for k, w in W.items():
        w._flush(); w._part(); out[f'w{k}'] = dict(w.st)
    json.dump(dict(out, **c), open(f'{D.OUT}/_stats29_life29.json', 'w'), indent=1)
    with open(f'{D.OUT}/_samples29_life29.jsonl', 'w') as f:
        for x in samp: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    print('DOMAIN life29', json.dumps(out), json.dumps(c), flush=True); print('BUILD29_DONE', flush=True)
if __name__ == '__main__':
    main()
