import re
s = open('/opt/t18/bench26/bench26x.sh').read()
old = 'grep -q "\\"$need\\": [0-9]"; then say "$m already scored"'
assert s.count(old) == 1, 'skip line'
s = s.replace(old, 'tail -1 | grep "\\"avg8\\": [0-9]" | grep "\\"gsm8k_8shot_cot\\": [0-9]" | grep -q "\\"$need\\": [0-9]"; then say "$m already scored"')
old2 = '  mkdir -p $o; t0=$(date +%s)'
assert s.count(old2) == 1, 'mkdir line'
s = s.replace(old2, '  [ -d $o ] && { mv $o $o.fail_$(date +%s); say "$m: rerun (incomplete row), old outputs moved aside"; }\n' + old2)
s = s.replace('say BENCH26_DONE', 'say BENCH26_RERUN_DONE')
s = s.replace('"start (vLLM generation, parallel parts)', '"rerun pass (models missing avg8 or GSM8K)')
open('/opt/t18/bench26/bench26r.sh', 'w').write(s)
print('MKR ok')
