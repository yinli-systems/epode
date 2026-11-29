"""pilot_profile.py FILE.json.gz OUT_PREFIX [N_SAMPLE=40] -- schema, field stats, length quantiles, random sample for reading."""
import os,sys,gzip,json,random,collections,statistics
p,out=sys.argv[1],sys.argv[2]; N=int(sys.argv[3]) if len(sys.argv)>3 else 40
FILT=os.environ.get("FILT"); HEAD=int(os.environ.get("HEAD",1000)); TAIL=int(os.environ.get("TAIL",300)); random.seed(int(os.environ.get("SEED",1))); docs=[]
with gzip.open(p,"rt",encoding="utf-8") as fh:
    for i,l in enumerate(fh):
        d=json.loads(l)
        if FILT and not eval(FILT): continue
        if i<20000 or random.random()<0.002: docs.append(d)
        if i>=400000: break
print("docs read",len(docs),"keys",list(docs[0].keys()))
for k in docs[0]:
    if k=="text": continue
    v=[str(d.get(k))[:200] for d in docs]
    print("--",k,"sample:",v[0][:300])
L=sorted(len(d["text"]) for d in docs)
print("len quantiles",[L[int(len(L)*q)] for q in (0,.05,.25,.5,.75,.95,.99)],"mean",sum(L)//len(L))
print("share>=30k chars",sum(x>=30000 for x in L)/len(L),"chars share",sum(x for x in L if x>=30000)/sum(L))
for k in ("metadata",):
    m=[d.get(k) for d in docs if isinstance(d.get(k),dict)]
    if m:
        c=collections.defaultdict(collections.Counter)
        for x in m:
            for kk,vv in x.items(): c[kk][str(vv)[:40]]+=1
        for kk,cc in c.items(): print("meta",kk,len(cc),cc.most_common(6))
s=random.sample(docs,min(N,len(docs)))
with open(out,"w") as f:
    for i,d in enumerate(s):
        t=d["text"]; f.write(f"\n=====[{i}] id={d.get('id')} len={len(t)} meta={str(d.get('metadata'))[:300]}\n{t[:HEAD]}\n ...[END]... \n{t[-TAIL:] if len(t)>HEAD else ''}\n")
