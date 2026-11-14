import json,re,collections
def load(p,task_pref=None):
    R={}
    for l in open(p):
        d=json.loads(l)
        for k in ('doc','resps','filtered'):
            if isinstance(d.get(k),str):
                try: d[k]=json.loads(d[k])
                except Exception: pass
        R[(d['task'],d['doc_id'])]=d
    return R
L='ABCDEFGHIJ'
def am(x): return max(range(len(x)),key=lambda i:x[i])
def mmlu(path,name):
    R=load(path); sub=collections.defaultdict(list); pred=collections.Counter(); gold=collections.Counter(); acc_by_gold=collections.defaultdict(list)
    for (t,i),d in R.items():
        ll=[r[0] for r in d['resps']]; p=am(ll); g=d['target']
        s=t.replace('mmlu_',''); sub[s].append(p==g); pred[L[p]]+=1; gold[L[g]]+=1; acc_by_gold[L[g]].append(p==g)
    n=sum(len(v) for v in sub.values()); tot=sum(sum(v) for v in sub.values())/n
    macro=sum(sum(v)/len(v) for v in sub.values())/len(sub)
    print(f'== MMLU {name} n={n} micro={100*tot:.2f} macro={100*macro:.2f}')
    print('  pred letters %:',{k:round(100*v/n,1) for k,v in sorted(pred.items())},' gold %:',{k:round(100*v/n,1) for k,v in sorted(gold.items())})
    print('  acc by gold letter:',{k:round(100*sum(v)/len(v),1) for k,v in sorted(acc_by_gold.items())})
    return {k:(sum(v)/len(v),len(v)) for k,v in sub.items()},macro
A,ma=mmlu('/opt/t18/avg8q/res_avg_27000/mmlu/mmlu.samples.jsonl','r27')
B,mb=mmlu('/opt/t18/avg8q_ctl/res_avg_1/mmlu/mmlu.samples.jsonl','soup6')
rows=sorted(A.items(),key=lambda x:x[1][0])
print('  weakest 12 subjects (r27 acc, soup6 acc, delta vs macro):')
for k,(a,n) in rows[:12]: print(f'    {k:38s} n={n:4d} r27={100*a:5.1f} soup6={100*B[k][0]:5.1f} vs_avg={100*(a-ma):+5.1f}')
print('  strongest 6:')
for k,(a,n) in rows[-6:]: print(f'    {k:38s} n={n:4d} r27={100*a:5.1f}')
# group
grp={'stem':['abstract_algebra','anatomy','astronomy','college_biology','college_chemistry','college_computer_science','college_mathematics','college_physics','computer_security','conceptual_physics','electrical_engineering','elementary_mathematics','high_school_biology','high_school_chemistry','high_school_computer_science','high_school_mathematics','high_school_physics','high_school_statistics','machine_learning'],
'humanities':['formal_logic','high_school_european_history','high_school_us_history','high_school_world_history','international_law','jurisprudence','logical_fallacies','moral_disputes','moral_scenarios','philosophy','prehistory','professional_law','world_religions']}
# CoT
C=load('/opt/t18/cot/ours_soup6/mmlu_flan_cot_fewshot.samples.jsonl')
cs=collections.defaultdict(list); fails=collections.Counter(); cp=collections.Counter(); ex=[]
def loopy(t):
    w=t.split()
    if len(w)<40: return False
    grams=collections.Counter(tuple(w[i:i+8]) for i in range(len(w)-8))
    return grams.most_common(1)[0][1]>=3
for (t,i),d in C.items():
    s=t.replace('mmlu_flan_cot_fewshot_',''); out=d['resps'][0][0] if isinstance(d['resps'][0],list) else d['resps'][0]
    ok=d['exact_match']; cs[s].append(ok)
    f=d['filtered'][0] if isinstance(d['filtered'],list) else d['filtered']
    has=bool(re.search(r'answer is \(?[A-D]',out))
    lp=loopy(out)
    kind='correct' if ok else ('loop' if lp else ('no_answer' if not has else 'wrong_answer'))
    fails[kind]+=1; cp[(s,kind)]+=1
    if kind=='wrong_answer' and s in('high_school_mathematics','elementary_mathematics','college_physics','high_school_chemistry'): ex.append((s,out[:300]))
n=len(C); print(f'== CoT MMLU soup6 n={n} acc={100*sum(fails["correct"] for _ in [0])/n:.2f}', {k:round(100*v/n,1) for k,v in fails.items()})
rows=[]
for s,v in cs.items():
    if s in B: rows.append((100*(sum(v)/len(v)-B[s][0]),s,100*sum(v)/len(v),100*B[s][0],len(v),100*cp[(s,'loop')]/len(v),100*cp[(s,'no_answer')]/len(v)))
rows.sort()
print('  largest CoT losses (cot - direct, soup6):')
for r in rows[:14]: print(f'    {r[1]:38s} n={r[4]:3d} cot={r[2]:5.1f} direct={r[3]:5.1f} d={r[0]:+6.1f} loop%={r[5]:4.1f} noans%={r[6]:4.1f}')
print('  CoT gains:')
for r in rows[-6:]: print(f'    {r[1]:38s} n={r[4]:3d} cot={r[2]:5.1f} direct={r[3]:5.1f} d={r[0]:+6.1f}')
import random; random.seed(0)
for s,o in random.sample(ex,4): print('  EX',s,'|',o.replace('\n',' ')[:300])
# loop examples
lx=[(t,d['resps'][0][0]) for (t,i),d in C.items() if loopy(d['resps'][0][0])]
for t,o in random.sample(lx,3): print('  LOOP',t,'|',o.replace('\n',' ')[-250:])
# MMLU-Pro
def pro(path,name):
    R=load(path); cat=collections.defaultdict(list); pred=collections.Counter(); gold=collections.Counter(); n=0
    for (t,i),d in R.items():
        ll=[r[0] for r in d['resps']]; p=am(ll); g=L.index(d['target']) if isinstance(d['target'],str) else d['target']
        cat[d['doc']['category']].append(p==g); n+=1
        # predicted letter relative to number of options
        pred[L[p]]+=1; gold[L[g]]+=1
    print(f'== MMLU-Pro {name} n={n} acc={100*sum(sum(v) for v in cat.values())/n:.2f}')
    print('  pred %',{k:round(100*v/n,1) for k,v in sorted(pred.items())}); print('  gold %',{k:round(100*v/n,1) for k,v in sorted(gold.items())})
    for k,v in sorted(cat.items(),key=lambda x:sum(x[1])/len(x[1])): print(f'    {k:18s} n={len(v):5d} acc={100*sum(v)/len(v):.1f}')
pro('/opt/t18/avg8q/res_avg_27000/pro/leaderboard_mmlu_pro.samples.jsonl','r27')
pro('/opt/t18/avg8q_ctl/res_avg_1/pro/leaderboard_mmlu_pro.samples.jsonl','soup6')
