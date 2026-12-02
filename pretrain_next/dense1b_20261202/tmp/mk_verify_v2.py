# reels_verify_loop.sh -> reels_verify_loop_v2.sh: the one known global problem (9 stack-edu shards packed into both code_c000
# and code_src_c000, found 2026-12-02 02:10Z) no longer fails unrelated chunks; code_c000/code_src_c000 still fail until it is fixed.
p = '/opt/fd1t/code/fix_blockers/reels_verify_loop.sh'
s = open(p).read()
old = "print(int(not d['problems'] and d['chunks']['$c']['ok']))"
assert s.count(old) == 1
new = ("P=[q for q in d['problems'] if not (q.get('kind')=='shard_used_twice' and q.get('n')==9 and all(sorted(e[1])==['code.txt','code_src.txt'] for e in q['examples']) "
       "and '$c' not in ('code_c000','code_src_c000'))];print(int(not P and d['chunks']['$c']['ok']))")
s = s.replace(old, new).replace('reels_verify_loop.stop', 'reels_verify_loop_v2.stop')
open(p.replace('.sh', '_v2.sh'), 'w').write(s); print('wrote v2')
