p = '/opt/fd1t/code/fix_blockers/launch_readiness_check.sh'
s = open(p).read()
assert 'ALL_DATA_READY_STRICT' not in s
lines = s.rstrip('\n').split('\n')
i = max(k for k, l in enumerate(lines) if 'ALL_DATA_READY' in l)
add = ['# rule: no fallback. STRICT = the same checks plus make_mix_1t WITHOUT --launch-fallback (epoch caps enforced, rc must be 0)',
       'rc_strict=$($PY code/fix_blockers/make_mix_1t.py reels_s1 --days-ahead $DAYS >/dev/null 2>&1; echo $?)',
       'echo "STRICT (no fallback) make_mix_1t rc=$rc_strict"; [ "$rc_strict" = 0 ] && [ "$ok" = 1 ] && echo ALL_DATA_READY_STRICT=yes || echo ALL_DATA_READY_STRICT=no']
lines[i + 1:i + 1] = add
open(p, 'w').write('\n'.join(lines) + '\n'); print('patched after line', i + 1)
