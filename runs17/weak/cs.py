import json,sys,re,collections
from tokenizers import Tokenizer
tok=Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
P={'r27':'/opt/t18/avg8q/res_avg_27000/avg8/hellaswag.samples.jsonl','soup6':'/opt/t18/avg8q_ctl/res_avg_1/avg8/hellaswag.samples.jsonl','falcon':'/opt/t18/base7b/tiiuae__falcon-7b/avg8/hellaswag.samples.jsonl'}
def pre(t):
    t=t.strip().replace(" [title]",". "); t=re.sub("\\[.*?\\]","",t); return t.replace("  "," ")
def load(p):
    R=collections.defaultdict(dict)
    for l in open(p):
        d=json.loads(l)
        for k in ('doc','resps','filtered'):
            if isinstance(d.get(k),str):
                try: d[k]=json.loads(d[k])
                except Exception: pass
        R[d['task']][d['doc_id']]=d
    return R
D={k:load(v) for k,v in P.items()}
def am(x): return max(range(len(x)),key=lambda i:x[i])
def hs(R,name,verbose):
    H=R['hellaswag']; g=collections.defaultdict(lambda:[0,0,0,0]); lab=collections.defaultdict(lambda:[0,0])
    win=collections.Counter(); ex=[]
    for i,d in H.items():
        doc=d['doc']; ends=[" "+pre(e) for e in doc['endings']]; ll=[r[0] for r in d['resps']]; gold=int(doc['label'])
        src=doc['source_id'].split('~')[0]
        nchar=[len(e) for e in ends]; ntok=[len(tok.encode(e).ids) for e in ends]
        pr=am(ll); pc=am([ll[j]/nchar[j] for j in range(4)]); pt=am([ll[j]/ntok[j] for j in range(4)])
        for key in (src,'all'):
            a=g[key]; a[0]+=1; a[1]+=pr==gold; a[2]+=pc==gold; a[3]+=pt==gold
        L=lab[(src,doc['activity_label'])]; L[0]+=1; L[1]+=pc==gold
        if pc!=gold:
            srt=sorted(range(4),key=lambda j:nchar[j])
            win['winner_shortest' if pc==srt[0] else 'winner_longest' if pc==srt[3] else 'winner_mid']+=1
            win['gold_shortest' if gold==srt[0] else 'gold_longest' if gold==srt[3] else 'gold_mid']+=1
            win['winner_shorter_than_gold' if nchar[pc]<nchar[gold] else 'winner_longer']+=1
            # lexical overlap with ctx
            cw=set(re.findall(r"[a-z]+",doc['ctx'].lower()))
            ov=lambda e: len(set(re.findall(r"[a-z]+",e.lower()))&cw)/max(1,len(set(re.findall(r"[a-z]+",e.lower()))))
            win['winner_more_ctx_overlap' if ov(ends[pc])>ov(ends[gold]) else 'gold_more_or_equal_overlap']+=1
            ex.append((src,doc['activity_label'],doc['ctx'][-160:],ends[gold][:120],ends[pc][:120]))
    print('== HellaSwag',name)
    for k,a in g.items(): print(f'  {k:12s} n={a[0]:5d} raw={100*a[1]/a[0]:.2f} char_norm={100*a[2]/a[0]:.2f} tok_norm={100*a[3]/a[0]:.2f}')
    if verbose:
        print('  wrong-winner stats', dict(win))
        rows=[(100*v[1]/v[0],v[0],k) for k,v in lab.items() if v[0]>=40]
        rows.sort(); print('  weakest groups (n>=40):')
        for r in rows[:22]: print(f'    {r[2][0][:4]} {r[2][1][:40]:40s} n={r[1]:4d} acc_norm={r[0]:.1f}')
        print('  strongest:'); 
        for r in rows[-6:]: print(f'    {r[2][0][:4]} {r[2][1][:40]:40s} n={r[1]:4d} acc_norm={r[0]:.1f}')
        # coarse wikihow category = activity_label
        json.dump(ex,open('/opt/t18/weak/hs_wrong_'+name+'.json','w'))
    return lab
labs={k:hs(D[k],k,k=='r27') for k in D}
# group gap vs falcon
rows=[]
for k,v in labs['r27'].items():
    f=labs['falcon'].get(k)
    if f and v[0]>=40: rows.append((100*v[1]/v[0]-100*f[1]/f[0],v[0],k,100*v[1]/v[0],100*f[1]/f[0]))
rows.sort(); print('== largest group gap r27 - falcon (n>=40)')
for r in rows[:20]: print(f'   {r[2][0][:4]} {r[2][1][:38]:38s} n={r[1]} ours={r[3]:.1f} falcon={r[4]:.1f} gap={r[0]:.1f}')
# total gap decomposition by source
for src in ('activitynet','wikihow'):
    a=[v for k,v in labs['r27'].items() if k[0]==src]; b=[v for k,v in labs['falcon'].items() if k[0]==src]
    print(src,'ours',sum(x[1] for x in a)/sum(x[0] for x in a),'falcon',sum(x[1] for x in b)/sum(x[0] for x in b), 'n',sum(x[0] for x in a))
# other tasks
for name in ('r27','soup6','falcon'):
    R=D[name]; print('== other tasks',name)
    for t in ('piqa','winogrande','boolq','arc_challenge','arc_easy','openbookqa','sciq'):
        T=R.get(t,{}); 
        if not T: continue
        n=len(T); acc=sum(d['acc'] for d in T.values())/n; an=sum(d.get('acc_norm',d['acc']) for d in T.values())/n
        s=f'  {t:14s} n={n} acc={100*acc:.2f} norm={100*an:.2f}'
        if t=='boolq':
            py=sum(am([r[0] for r in d['resps']])==1 for d in T.values())/n; gy=sum(int(d['target'])==1 for d in T.values())/n
            ay=[d['acc'] for d in T.values() if int(d['target'])==1]; an_=[d['acc'] for d in T.values() if int(d['target'])==0]
            s+=f' pred_yes={100*py:.1f} gold_yes={100*gy:.1f} acc|yes={100*sum(ay)/len(ay):.1f} acc|no={100*sum(an_)/len(an_):.1f}'
        if t=='piqa':
            lo=[d for d in T.values() if len(d['doc']['sol%d'%(d['doc']['label']+1)])>=len(d['doc']['sol%d'%(2-d['doc']['label'])])]
            s+=f' acc_norm|gold_longer={100*sum(d["acc_norm"] for d in lo)/len(lo):.1f} (n={len(lo)}) |gold_shorter={100*sum(d["acc_norm"] for d in T.values() if d not in lo)/(n-len(lo)):.1f}'
        if t=='winogrande':
            p2=sum(am([r[0] for r in d['resps']])==1 for d in T.values())/n
            s+=f' pred_option2={100*p2:.1f}'
        if t in('arc_challenge','openbookqa'):
            def gl(d):
                ch=d['doc']['choices']['text']; L=[len(c) for c in ch]; g=d['target']; return L[g]==max(L), L[g]==min(L)
            lg=[d['acc_norm'] for d in T.values() if gl(d)[0]]; sh=[d['acc_norm'] for d in T.values() if gl(d)[1]]
            s+=f' norm|gold_longest={100*sum(lg)/len(lg):.1f}(n={len(lg)}) norm|gold_shortest={100*sum(sh)/len(sh):.1f}(n={len(sh)})'
        print(s)
