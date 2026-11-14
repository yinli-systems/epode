import json,re,collections,random
random.seed(3)
def load(p):
    out=[]
    for l in open(p):
        d=json.loads(l)
        for k in ('doc','resps','filtered'):
            if isinstance(d.get(k),str):
                try: d[k]=json.loads(d[k])
                except Exception: pass
        out.append(d)
    return out
NUM=r'-?\d[\d,]*\.?\d*'
def nums(s): 
    r=[]
    for x in re.findall(r'\d[\d,]*\.?\d*',s):
        try: r.append(float(x.replace(',','').rstrip('.')))
        except: pass
    return r
def arith_bad(out):
    bad=0; tot=0
    exprs=re.findall(r'<<([^=<>]+)=([^<>]+)>>',out)
    for line in re.split(r'[\n.](?!\d)',out):
        line=line.replace('×','*').replace('x ','* ').replace('$','').replace(',','')
        m=[]
        for seg in line.split('=')[:-1]:
            pass
        parts=line.split('=')
        for j in range(len(parts)-1):
            lhs=re.findall(r'[\d.()+\-*/ ]+$',parts[j]); rhs=re.match(r'\s*(-?\d+(?:\.\d+)?)',parts[j+1])
            if lhs and rhs and re.search(r'\d\s*[-+*/]\s*\(?\d',lhs[0]): m.append((lhs[0],rhs.group(1)))
        exprs+=m
    for e,v in exprs:
        e=e.replace('×','*').replace('x','*').replace(',','').replace('$','')
        try:
            val=eval(e,{'__builtins__':{}}); vv=float(v.replace(',','').rstrip('.'))
        except Exception: continue
        tot+=1
        if abs(val-vv)>0.011*max(1,abs(vv)) and abs(round(val)-vv)>0.5: bad+=1
    return bad,tot
def loopy(t):
    w=t.split(); 
    if len(w)<40: return False
    g=collections.Counter(tuple(w[i:i+8]) for i in range(len(w)-8)); return g.most_common(1)[0][1]>=3
def gold_val(d):
    t=d['target'] if isinstance(d['target'],str) else str(d['target'])
    m=re.findall(r'####\s*(.+)',t); s=m[-1] if m else t
    n=nums(s); return n[-1] if n else None
def steps(sol): return len([l for l in sol.split('\n') if '=' in l])
def classify(d,ans_pat):
    out=d['resps'][0][0] if isinstance(d['resps'][0],list) else d['resps'][0]
    if d['exact_match']: return 'correct',out
    f=d['filtered'][0] if isinstance(d['filtered'],list) else d['filtered']
    if loopy(out): return 'loop/repeat',out
    if f=='[invalid]' or not re.search(ans_pat,out): return 'no_final_answer',out
    b,t=arith_bad(out)
    if b: return 'arithmetic_slip',out
    g=gold_val(d); on=nums(out)
    if g is not None and any(abs(x-g)<1e-6 for x in on[:-1]): return 'right_value_wrong_final',out
    return 'wrong_plan_or_misread',out
def run(path,name,ans_pat,goldsol=None,extra=None):
    D=load(path); c=collections.Counter(); bystep=collections.defaultdict(lambda:[0,0]); ex=collections.defaultdict(list); trunc=0
    pt=collections.defaultdict(lambda:collections.Counter())
    for d in D:
        k,out=classify(d,ans_pat); c[k]+=1; ex[k].append((d['doc']['question'][:260],out[:420],str(d['target'])[-30:]))
        if goldsol:
            s=steps(goldsol(d)); s=min(s,9); bystep[s][0]+=1; bystep[s][1]+=d['exact_match']
        if extra: pt[d['doc'][extra]][k]+=1
    n=len(D); print(f'== {name} n={n} acc={100*c["correct"]/n:.1f}', {k:round(100*v/n,1) for k,v in c.most_common()})
    if goldsol: print('   acc by gold steps:',{k:f'{100*v[1]/v[0]:.0f}% n={v[0]}' for k,v in sorted(bystep.items())})
    if extra:
        for p,cc in sorted(pt.items()):
            m=sum(cc.values()); print(f'   {p:28s} n={m:4d} acc={100*cc["correct"]/m:5.1f} '+' '.join(f'{k}={100*v/m:.0f}' for k,v in cc.most_common() if k!='correct'))
    return ex,D
ex,_=run('/opt/t18/avg8q/res_avg_27000/gen/gsm8k_cot.samples.jsonl','GSM8K 8-shot CoT r27',r'answer is',lambda d:d['doc']['answer'])
for k in ('arithmetic_slip','wrong_plan_or_misread','right_value_wrong_final','no_final_answer'):
    for q,o,t in random.sample(ex[k],min(2,len(ex[k]))): print('  EX',k,'| Q:',q.replace('\n',' '),'| OUT:',o.replace('\n',' '),'| GOLD',t.replace('\n',' '))
H='/opt/t18/heldmath/ours_soup6/'
run(H+'gsm8k.samples.jsonl','GSM8K 5-shot soup6',r'####',lambda d:d['doc']['answer'])
run(H+'gsm_symbolic_1k.samples.jsonl','GSM-Sym soup6',r'####',lambda d:d['doc']['answer'])
exp1,D1=run(H+'gsm_symbolic_p1_1k.samples.jsonl','GSM-Sym P1 soup6',r'####',lambda d:d['doc']['answer'])
exp2,D2=run(H+'gsm_symbolic_p2_1k.samples.jsonl','GSM-Sym P2 soup6',r'####',lambda d:d['doc']['answer'])
# output steps vs gold steps for P2
for nm,D in (('P1',D1),('P2',D2)):
    short=0; ln=[]
    for d in D:
        out=d['resps'][0][0]; so=len([l for l in out.split('\n#### ')[0].split('\n') if '=' in l]); sg=steps(d['doc']['answer']); ln.append((sg,so))
        if so<sg: short+=1
    print(f'  {nm}: mean gold steps={sum(a for a,b in ln)/len(ln):.1f} mean our steps={sum(b for a,b in ln)/len(ln):.1f} fewer-steps-than-gold={100*short/len(ln):.0f}%')
for k in ('wrong_plan_or_misread','arithmetic_slip'):
    for q,o,t in random.sample(exp2[k],min(2,len(exp2[k]))): print('  EXP2',k,'| Q:',q.replace('\n',' '),'| OUT:',o.replace('\n',' '),'| GOLD',t.replace('\n',' ')[-30:])
exg,DG=run(H+'gsm_plus_nct.samples.jsonl','GSM-Plus soup6',r'####',lambda d:d['doc']['solution'],'perturbation_type')
# distractor
dt=[d for d in DG if d['doc']['perturbation_type']=='distractor insertion']; took=0; wrong=0
for d in dt:
    if d['exact_match']: continue
    wrong+=1; qn=set(nums(d['doc']['question']))-set(nums(d['doc']['seed_question'])); out=d['resps'][0][0]
    if qn and any(x in qn for x in nums(out)): took+=1
print(f'  distractor insertion: wrong={wrong} of {len(dt)}, wrong answers that use a distractor number={took} ({100*took/max(1,wrong):.0f}%)')
for d in random.sample([d for d in dt if not d['exact_match']],2): print('  EXD | Q:',d['doc']['question'][:300],'| OUT:',d['resps'][0][0][:350].replace('\n',' '))
