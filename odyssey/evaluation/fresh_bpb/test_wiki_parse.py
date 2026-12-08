import sys, urllib.request
sys.argv = ['x', '/tmp/none', '1', 'none']
src = open(sys.argv[0] if False else 'fetch_fresh.py').read(); src = src[:src.index("which = sys.argv[3]")]
g = {}; exec(compile(src.replace("os.makedirs(OUT, exist_ok=True); ", ""), 'f', 'exec'), g)
for lang, t, hdr in (('en', 'Python_(programming_language)', {}), ('zh', '%E8%87%BA%E7%81%A3', {'Accept-Language': 'zh-cn'})):
    u = f'https://{lang}.wikipedia.org/api/rest_v1/page/html/{t}'
    h = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'fresh-bpb-eval/1.0', **hdr}), timeout=60).read().decode()
    tx = g['wiki_text'](h); print(lang, len(tx)); print(tx[:500].replace('\n', ' | ')); print('...', tx[-250:].replace('\n', ' | '))
