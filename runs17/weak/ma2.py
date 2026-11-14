import json,re,collections,random,subprocess
from tokenizers import Tokenizer
tok=Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
random.seed(4)
print(subprocess.run("grep -rhoE 'max_gen_toks[^,; ]*|gen_kwargs[^ ]*|--gen[^ ]*' /opt/t18/heldmath/*.sh /opt/t18/heldmath/*.log /opt/t18/heldmath/ours_soup6/*.json 2>/dev/null | sort | uniq -c | head",shell=True,capture_output=True,text=True).stdout)
def load(p):
    out=[]
    for l in open(p):
        d=json.loads(l)
        if d['filter']!='strict-match': continue
        for k in ('doc','resps','filtered'):
            if isinstance(d.get(k),str):
                try: d[k]=json.loads(d[k])
                except Exception: pass
        out.append(d)
    return out
def nums(s):
    r=[]
    for x in re.findall(r'\d[\d,]*\.?\d*',s):
        try: r.append(float(x.replace(',','').rstrip('.')))
        except: pass
    return r
H='/opt/t18/heldmath/ours_soup6/'
for f in ('gsm_symbolic_p1_1k','gsm_symbolic_p2_1k','gsm8k','gsm_plus_nct'):
    D=load(H+f+'.samples.jsonl'); L=[]; na=0; hit=0
    for d in D:
        o=d['resps'][0][0]; n=len(tok.encode(o).ids)
        if '####' not in o: na+=1; L.append(n); hit+= n>=250
    import statistics
    print(f, 'n',len(D),'no ####:',na, 'median toks of those',statistics.median(L) if L else 0,'max',max(L) if L else 0, '>=250 toks',hit)
D=load(H+'gsm_plus_nct.samples.jsonl'); dt=[d for d in D if d['doc']['perturbation_type']=='distraction insertion']
w=[d for d in dt if not d['exact_match']]; took=0
for d in w:
    qn=set(nums(d['doc']['question']))-set(nums(d['doc']['seed_question']))
    if qn and any(x in qn for x in nums(d['resps'][0][0])): took+=1
print('distraction insertion n',len(dt),'wrong',len(w),'wrong using a distractor number',took)
for d in random.sample(w,3): print('EXD | Q:',d['doc']['question'][:320].replace('\n',' '),'| OUT:',d['resps'][0][0][:380].replace('\n',' '),'| GOLD',d['doc']['answer'])
