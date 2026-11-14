import json,collections,re,random,subprocess
random.seed(2)
L='ABCDEFGHIJ'
def J(x): 
    if isinstance(x,str):
        try: return json.loads(x)
        except: return x
    return x
dr={}
for l in open('/opt/t18/avg8q_ctl/res_avg_1/pro/leaderboard_mmlu_pro.samples.jsonl'):
    d=json.loads(l); doc=J(d['doc']); ll=[r[0] for r in J(d['resps'])]; g=L.index(d['target'])
    dr[doc['question_id']]=(max(range(len(ll)),key=lambda i:ll[i])==g)
def loopy(t):
    w=t.split()
    if len(w)<40: return False
    g=collections.Counter(tuple(w[i:i+8]) for i in range(len(w)-8)); return g.most_common(1)[0][1]>=3
cat=collections.defaultdict(lambda:collections.Counter()); ex=[]
for l in open('/opt/t18/cot/ours_soup6_pro25/mmlu_pro__max_gen_toks-1024.samples.jsonl'):
    d=json.loads(l); doc=J(d['doc']); out=J(d['resps'])[0][0]; ok=d.get('exact_match',0)
    c=cat[doc['category']]; c['n']+=1; c['cot']+=ok; c['direct']+=dr.get(doc['question_id'],0)
    has=bool(re.search(r'answer is \(?[A-J]',out))
    k='correct' if ok else 'loop' if loopy(out) else 'no_answer' if not has else 'wrong'
    c[k]+=1
    if k=='wrong' and doc['category'] in ('math','physics','chemistry'): ex.append((doc['category'],out[-300:]))
T=collections.Counter()
for k,c in cat.items(): T.update(c)
print(f"MMLU-Pro CoT 25% soup6 n={T['n']} cot={100*T['cot']/T['n']:.1f} direct(same items)={100*T['direct']/T['n']:.1f} loop={100*T['loop']/T['n']:.1f}% no_answer={100*T['no_answer']/T['n']:.1f}%")
for k,c in sorted(cat.items(),key=lambda x:(x[1]['cot']-x[1]['direct'])/x[1]['n']):
    print(f"  {k:18s} n={c['n']:4d} cot={100*c['cot']/c['n']:5.1f} direct={100*c['direct']/c['n']:5.1f} loop={100*c['loop']/c['n']:4.1f} noans={100*c['no_answer']/c['n']:4.1f}")
for c,o in random.sample(ex,3): print('  EX',c,'|',o.replace('\n',' '))
print(subprocess.run("cat /opt/t18/weak/genlock.log; tail -c 300 /opt/t18/weak/gen.log",shell=True,capture_output=True,text=True).stdout)
