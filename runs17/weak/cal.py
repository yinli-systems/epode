import json,collections,subprocess
L='ABCDEFGHIJ'
def run(p,name):
    D=[]
    for l in open(p):
        d=json.loads(l); 
        for k in ('doc','resps'):
            if isinstance(d[k],str): d[k]=json.loads(d[k])
        ll=[r[0] for r in d['resps']]; g=d['target']; g=L.index(g) if isinstance(g,str) else g
        D.append((ll,g))
    # letter prior = mean log-prob of letter position (2-fold cross-fit to avoid leakage)
    acc0=sum(max(range(len(ll)),key=lambda i:ll[i])==g for ll,g in D)/len(D); ok=0
    for f in (0,1):
        tr=[x for i,x in enumerate(D) if i%2!=f]; te=[x for i,x in enumerate(D) if i%2==f]
        s=collections.defaultdict(float); c=collections.Counter()
        for ll,g in tr:
            import math; m=max(ll); z=math.log(sum(math.exp(v-m) for v in ll))+m
            for i,v in enumerate(ll): s[i]+=v-z; c[i]+=1
        pr={i:s[i]/c[i] for i in s}
        for ll,g in te:
            ok+= max(range(len(ll)),key=lambda i:ll[i]-pr[i])==g
    print(f'{name}: raw {100*acc0:.2f} -> position-calibrated {100*ok/len(D):.2f}')
run('/opt/t18/avg8q/res_avg_27000/pro/leaderboard_mmlu_pro.samples.jsonl','MMLU-Pro r27')
run('/opt/t18/avg8q_ctl/res_avg_1/pro/leaderboard_mmlu_pro.samples.jsonl','MMLU-Pro soup6')
run('/opt/t18/avg8q/res_avg_27000/mmlu/mmlu.samples.jsonl','MMLU r27')
print(subprocess.run("cat /opt/t18/weak/genlock.log; tail -c 600 /opt/t18/weak/gen.log; ls /opt/t18/cot/ours_soup6_pro25; tail -2 /opt/t18/cot/ours_soup6_pro25.log",shell=True,capture_output=True,text=True).stdout)
