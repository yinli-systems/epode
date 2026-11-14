import json,re,collections,random
def load(p):
    R={}
    for l in open(p):
        d=json.loads(l)
        if d['task']!='hellaswag': continue
        for k in ('doc','resps'):
            if isinstance(d.get(k),str): d[k]=json.loads(d[k])
        R[d['doc_id']]=d
    return R
A=load('/opt/t18/avg8q/res_avg_27000/avg8/hellaswag.samples.jsonl'); F=load('/opt/t18/base7b/tiiuae__falcon-7b/avg8/hellaswag.samples.jsonl')
def pre(t):
    t=t.strip().replace(" [title]",". "); t=re.sub("\\[.*?\\]","",t); return t.replace("  "," ")
def pn(d):
    e=[" "+pre(x) for x in d['doc']['endings']]; ll=[r[0] for r in d['resps']]
    return max(range(4),key=lambda j:ll[j]/len(e[j])), e
def ov(e,ctx):
    cw=set(re.findall(r"[a-z]+",ctx.lower())); w=set(re.findall(r"[a-z]+",e.lower())); return len(w&cw)/max(1,len(w))
for nm,R in (('ours',A),('falcon',F)):
    c=collections.Counter()
    for d in R.values():
        p,e=pn(d); g=int(d['doc']['label'])
        if p!=g: c['more' if ov(e[p],d['doc']['ctx'])>ov(e[g],d['doc']['ctx']) else 'less']+=1
        # average overlap of chosen ending vs gold over all
        c['chosen_ov']+=ov(e[p],d['doc']['ctx']); c['gold_ov']+=ov(e[g],d['doc']['ctx'])
    print(nm,dict(c))
# margin of gold vs winner in per-char for ours where falcon right
both=collections.Counter(); ex=[]
for i,d in A.items():
    pa,e=pn(d); pf,_=pn(F[i]); g=int(d['doc']['label'])
    both[(pa==g,pf==g)]+=1
    if pa!=g and pf==g and d['doc']['activity_label'] in ('Personal Care and Style','Food and Entertaining','Relationships','Family Life'):
        ex.append((d['doc']['activity_label'],pre(d['doc']['ctx'])[-200:],e[g][:150],e[pa][:150]))
print({str(k):v for k,v in both.items()})
random.seed(1); 
for x in random.sample(ex,10): print('---',x[0],'\n CTX:',x[1],'\n GOLD:',x[2],'\n OURS:',x[3])
