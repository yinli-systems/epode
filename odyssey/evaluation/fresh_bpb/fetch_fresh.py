#!/usr/bin/env python3
"""fetch_fresh.py OUT_DIR [N] (local Mac, stdlib only, nice 19; 2026-12-04 04:20 Dubai).

.

The trainer's validation BPB (heldout_v1) comes from the same sources as the training data, so it measures fit to the training
distribution, not generalisation, and it cannot compare models trained on those sources (Saga) fairly. This builds a FRESH set:
documents created after every training source's cutoff (2026-10 or later; the flagship's corpora are <= 2025 snapshots), N per domain.
  en_wiki_new   English Wikipedia articles created in the last 30 days (recentchanges rctype=new), plain-text extract >= 3000 chars
  zh_wiki_new   Chinese Wikipedia, same, simplified (variant=zh-cn), >= 1500 chars
  math_se_new   Math StackExchange questions created since 2026-10-15, score >= 2, with the top-voted answer (score >= 1); HTML -> text, LaTeX kept
  arxiv_math_new arXiv math.* submissions since 2026-11-01: title + abstract
  code_new      GitHub repos created since 2026-10-01, not forks, MIT or Apache-2.0, >= 10 stars; 1-2 source files per repo
                (1.5-40 KB, no tests/vendor/generated/minified), 6 languages
Every record: id, domain, source, url, created, license, text. Text is capped at 24000 characters (the BPB scorer uses the first 4096 tokens).
Generic User-Agent, polite delays; GitHub via the local gh CLI (own login, read-only public data)."""
import html, json, os, re, subprocess, sys, time, urllib.parse, urllib.request
OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 150
os.makedirs(OUT, exist_ok=True); UA = {'User-Agent': 'fresh-bpb-eval/1.0'}
def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read().decode('utf-8', 'replace')
        except Exception as e:
            print('retry', url[:100], repr(e)[:80], flush=True); time.sleep(30 * (i + 1))
    raise SystemExit('FETCH_FAIL ' + url[:120])
from html.parser import HTMLParser
class _WT(HTMLParser):
    """Wikipedia REST html -> plain text: paragraphs, headings (as == X ==), list items; drops tables, infoboxes, navboxes,
    references, footnote markers, figures, math fallback images and style/script. Skipped regions are tracked with a tag-depth
    counter (every start tag inside +1, every end tag -1; void elements never counted)."""
    SKIP = {'table', 'style', 'script', 'sup', 'figure', 'math', 'noscript'}
    VOID = {'img', 'br', 'hr', 'meta', 'link', 'wbr', 'input', 'source', 'track', 'area', 'base', 'col', 'embed', 'param'}
    def __init__(s):
        super().__init__(); s.out, s.skip, s.cur = [], 0, []
    def handle_starttag(s, tag, a):
        if tag in s.VOID: return
        a = dict(a); cls = a.get('class') or ''
        if s.skip or tag in s.SKIP or any(c in cls for c in ('reflist', 'references', 'navbox', 'infobox', 'hatnote', 'mw-empty-elt', 'thumb', 'gallery', 'mw-ref', 'metadata', 'ambox', 'sidebar')) or a.get('role') == 'navigation':
            s.skip += 1; return
        if tag in ('p', 'li', 'h2', 'h3', 'h4', 'dd', 'dt'): s.cur = []
    def handle_startendtag(s, tag, a):
        return
    def handle_endtag(s, tag):
        if tag in s.VOID: return
        if s.skip:
            s.skip -= 1; return
        if tag in ('p', 'li', 'dd', 'dt'):
            t = re.sub(r'\s+', ' ', ''.join(s.cur)).strip()
            if t: s.out.append(('- ' if tag == 'li' else '') + t)
            s.cur = []
        elif tag in ('h2', 'h3', 'h4'):
            t = re.sub(r'\s+', ' ', ''.join(s.cur)).strip()
            if t: s.out.append('== ' + t + ' ==')
            s.cur = []
    def handle_data(s, d):
        if not s.skip: s.cur.append(d)
def wiki_text(h):
    p = _WT(); p.feed(h); out = p.out
    END = re.compile(r'^== (References|External links|See also|Further reading|Notes|Sources|Bibliography|Citations|Footnotes|参考资料|参考文献|外部链接|参见|注释|延伸阅读|脚注|相关条目) ==$')
    for k, l in enumerate(out):
        if END.match(l): out = out[:k]; break                    # drop reference / link-list sections at the end
    while out and out[-1].startswith('== '): out.pop()          # trailing empty headings
    t = '\n\n'.join(out)
    return re.sub(r'\n{3,}', '\n\n', t).strip()
def save(name, recs):
    with open(f'{OUT}/{name}.jsonl', 'w') as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('SAVED', name, len(recs), 'docs', sum(len(r['text']) for r in recs), 'chars', flush=True)
def wiki(lang, minc, name):
    api = f'https://{lang}.wikipedia.org/w/api.php'; titles, cont = [], {}
    while len(titles) < N * 3:
        q = dict(action='query', list='recentchanges', rctype='new', rcnamespace=0, rclimit=500, rcprop='title|timestamp|sizes', format='json', **cont)
        d = json.loads(get(api + '?' + urllib.parse.urlencode(q))); titles += [(c['title'], c['timestamp']) for c in d['query']['recentchanges'] if c.get('newlen', 0) >= (8000 if lang == 'en' else 5000)]
        if 'continue' not in d: break
        cont = d['continue']; time.sleep(0.5)
    titles = [t for t in titles if not re.search(r'^(List of|Lists of)|\(disambiguation\)|列表$|消歧义', t[0])]
    recs, seen = [], set(); hdr = {'Accept-Language': 'zh-cn'} if lang == 'zh' else {}
    for t, ts in titles:
        if t in seen: continue
        url = f'https://{lang}.wikipedia.org/api/rest_v1/page/html/' + urllib.parse.quote(t.replace(' ', '_'), safe='')
        h = None
        for k in range(4):                     # 429: wait and retry the same title (30/60/90 s); 404 etc.: skip it
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **hdr}), timeout=60) as r: h = r.read().decode('utf-8', 'replace')
                break
            except Exception as e:
                if '429' not in repr(e): print('skip', t[:40], repr(e)[:60], flush=True); break
                print('wait429', t[:40], flush=True); time.sleep(30 * (k + 1))
        if h is None: continue
        tx = wiki_text(h)
        if len(tx) >= minc:
            seen.add(t); recs.append(dict(id=f'{name}:{t}', domain=name, source=f'{lang}.wikipedia new article (REST html)', url=url.replace('/api/rest_v1/page/html/', '/wiki/'),
                                          created=ts, license='CC BY-SA 4.0', text=(t + '\n\n' + tx)[:24000]))
        if len(recs) >= N: break
        if len(recs) % 10 == 0 and len(recs): print('progress', name, len(recs), flush=True)
        time.sleep(3.0)                        # 1 request / 3 s: the REST endpoint throttled 1 req/s from this client (12-04)
    save(name, recs[:N])
def h2t(s):
    s = re.sub(r'<pre><code>(.*?)</code></pre>', lambda m: '\n' + m.group(1) + '\n', s, flags=re.S)
    s = re.sub(r'<br\s*/?>|</p>|</li>|</h\d>', '\n', s); s = re.sub(r'<li>', '- ', s); s = re.sub(r'<[^>]+>', '', s)
    return re.sub(r'\n{3,}', '\n\n', html.unescape(s)).strip()
def math_se():
    base = 'https://api.stackexchange.com/2.3'; frm = int(time.mktime(time.strptime('2026-10-15', '%Y-%m-%d')))
    qs, page = [], 1
    while len(qs) < N * 3 and page <= 6:
        d = json.loads(get(f'{base}/questions?' + urllib.parse.urlencode(dict(order='desc', sort='votes', site='math', filter='withbody', fromdate=frm, pagesize=100, page=page))))
        qs += [q for q in d['items'] if q['score'] >= 2 and q.get('answer_count', 0) > 0]; page += 1; time.sleep(1)
        if not d.get('has_more'): break
    recs = []
    for i in range(0, len(qs), 100):
        ids = ';'.join(str(q['question_id']) for q in qs[i:i + 100])
        d = json.loads(get(f'{base}/questions/{ids}/answers?' + urllib.parse.urlencode(dict(order='desc', sort='votes', site='math', filter='withbody', pagesize=100))))
        best = {}
        for a in d['items']:
            if a['score'] >= 1 and (a['question_id'] not in best or a['score'] > best[a['question_id']]['score']): best[a['question_id']] = a
        for q in qs[i:i + 100]:
            a = best.get(q['question_id'])
            if not a: continue
            tx = html.unescape(q['title']) + '\n\n' + h2t(q['body']) + '\n\nAnswer:\n' + h2t(a['body'])
            if len(tx) >= 600:
                recs.append(dict(id=f'math_se_new:{q["question_id"]}', domain='math_se_new', source='math.stackexchange.com', url=q['link'],
                                 created=time.strftime('%Y-%m-%d', time.gmtime(q['creation_date'])), license='CC BY-SA 4.0', text=tx[:24000]))
        time.sleep(1)
        if len(recs) >= N: break
    save('math_se_new', recs[:N])
def arxiv():
    q = urllib.parse.urlencode(dict(search_query='cat:math.*', sortBy='submittedDate', sortOrder='descending', max_results=N * 2))
    x = get('https://export.arxiv.org/api/query?' + q); recs = []
    for e in re.findall(r'<entry>(.*?)</entry>', x, flags=re.S):
        g = lambda t: html.unescape(re.sub(r'\s+', ' ', (re.search(f'<{t}>(.*?)</{t}>', e, flags=re.S) or [None, ''])[1])).strip()
        pub = g('published')
        if pub < '2026-11-01': continue
        recs.append(dict(id='arxiv_math_new:' + g('id').rsplit('/', 1)[-1], domain='arxiv_math_new', source='arXiv math (title + abstract)', url=g('id'),
                         created=pub[:10], license='CC0 1.0 (arXiv metadata)', text=g('title') + '\n\n' + g('summary')))
    save('arxiv_math_new', recs[:N])
EXT = {'Python': ('.py',), 'TypeScript': ('.ts',), 'Go': ('.go',), 'Rust': ('.rs',), 'Java': ('.java',), 'C++': ('.cpp', '.cc', '.hpp')}
BAD = re.compile(r'(^|/)(test|tests|__tests__|vendor|node_modules|dist|build|third_party|generated|examples?)(/|$)|\.min\.|_pb2|\.d\.ts$|test_|_test\.', re.I)
def gh(path):
    r = subprocess.run(['gh', 'api', '-X', 'GET', path], capture_output=True, text=True, timeout=120)
    if r.returncode: print('gh fail', path[:100], r.stderr[:120], flush=True); return None
    return json.loads(r.stdout)
def code():
    per = -(-N // len(EXT)); recs = []
    for lang, exts in EXT.items():
        items = []
        for lic in ('mit', 'apache-2.0'):    # repeated license: qualifiers are ANDed by GitHub search, so one search per licence
            q = urllib.parse.quote(f'created:>=2026-10-01 fork:false stars:>=10 language:"{lang}" license:{lic}')
            items += (gh(f'search/repositories?q={q}&sort=stars&order=desc&per_page=40') or {'items': []})['items']; time.sleep(2)
        got = 0
        for repo in sorted(items, key=lambda r: -r['stargazers_count']):
            if got >= per: break
            t = gh(f'repos/{repo["full_name"]}/git/trees/{repo["default_branch"]}?recursive=1')
            if not t: continue
            files = [x for x in t.get('tree', []) if x['type'] == 'blob' and x['path'].endswith(exts) and 1500 <= x.get('size', 0) <= 40000 and not BAD.search(x['path'])]
            for f in sorted(files, key=lambda x: -x['size'])[:2]:
                if got >= per: break
                raw = f'https://raw.githubusercontent.com/{repo["full_name"]}/{repo["default_branch"]}/{urllib.parse.quote(f["path"])}'
                try: tx = get(raw)
                except SystemExit: continue
                if tx.count('\n') < 30 or max(len(l) for l in tx.split('\n')) > 400: continue
                recs.append(dict(id=f'code_new:{repo["full_name"]}:{f["path"]}', domain='code_new', source=f'github {lang}', url=raw, created=repo['created_at'][:10],
                                 license=(repo.get('license') or {}).get('spdx_id', '?'), lang=lang, text=f'// {f["path"]}\n' + tx[:24000] if lang != 'Python' else f'# {f["path"]}\n' + tx[:24000]))
                got += 1; time.sleep(0.3)
        print('code', lang, got, flush=True)
    save('code_new', recs)
which = sys.argv[3].split(',') if len(sys.argv) > 3 else ['en', 'zh', 'se', 'arxiv', 'code']
if 'se' in which: math_se()
if 'arxiv' in which: arxiv()
if 'code' in which: code()
if 'en' in which: wiki('en', 3000, 'en_wiki_new')
if 'zh' in which: wiki('zh', 1500, 'zh_wiki_new')
print('FETCH_DONE', flush=True)
