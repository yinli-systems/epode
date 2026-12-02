import json, glob, os, re, time, calendar
R = '/opt/fd1t/reels_s1'
ok = {}
for l in open('/opt/backup_20261201/progress.log'):
    m = re.match(r'(\S+) REELS_OK (\S+) state=final', l)
    if m: ok[m.group(2)] = calendar.timegm(time.strptime(m.group(1), '%Y-%m-%dT%H:%M:%SZ'))
tot = done = stale = 0; miss = []; st = []
for f in sorted(glob.glob(f'{R}/*_c[0-9][0-9][0-9]/CHUNK.json')):
    c = os.path.basename(os.path.dirname(f)); t = json.load(open(f))['stats']['tokens']; tot += t
    newest = max(os.path.getmtime(p) for p in glob.glob(f'{R}/{c}/part-*.u16') + [f])
    if c in ok and ok[c] >= newest - 5: done += t
    elif c in ok: stale += t; st.append(c)
    else: miss.append((c, round(t / 1e9, 2)))
print(f'reels total {tot/1e9:.1f}B  backed_up_current {done/1e9:.1f}B ({100*done/tot:.1f}%)  backed_up_but_changed_since {stale/1e9:.1f}B {st}')
print('not backed up:', miss)
