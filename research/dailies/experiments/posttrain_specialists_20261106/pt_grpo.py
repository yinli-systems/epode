"""RLVR with on-policy GRPO (Dr.GRPO advantages: reward minus group mean, no std). One update per rollout batch, so ratios stay 1 and no clipping is needed.
Rewards are programmatic: exact math answers and instruction checkers, with a penalty for repetition and for not finishing. All-equal groups are skipped.
python ace_grpo.py CKPT OUT [--think 0] [--B 32] [--G 8] [--max-new 1024] [--steps 100] [--lr 1e-6]"""
import argparse, json, math, os, random, re, time, numpy as np, torch, torch.nn.functional as F
import unibench_fast as UF
import keyframe_train_take5_v4 as K
import keyframe_extreme_backend as backend
import ace_sample as S
import multiprocessing as mp, sys as _sys
_sys.path.insert(0, '/opt/keyframe-v12-20261106'); _sys.path.insert(0, '/opt/omni-tide-20261102/specialist_smoke_20261106')
import pt_exec
from verified_mkc import same_math_answer, CODE_FENCE
PT = '/opt/keyframe-v12-20261106/pt'
from dpo_pairs_lib import check, rep
ap=argparse.ArgumentParser(); ap.add_argument('ckpt'); ap.add_argument('out'); ap.add_argument('--think',type=int,default=0); ap.add_argument('--B',type=int,default=32); ap.add_argument('--G',type=int,default=8); ap.add_argument('--max-new',type=int,default=1024); ap.add_argument('--steps',type=int,default=100); ap.add_argument('--lr',type=float,default=1e-6); ap.add_argument('--micro',type=int,default=16); ap.add_argument('--save-every',type=int,default=50); ap.add_argument('--mix',default='math=.5,gsm=.2,if=.3'); ap.add_argument('--T',type=float,default=1.0)
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True); torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cuda.enable_cudnn_sdp(False); torch._dynamo.config.recompile_limit=64
tr=json.load(open('data/ace_train/items.json')); dp=[x for x in json.load(open('data/dpo_prompts.json')) if x['c']]
q=lambda s:re.sub(r'^Question:\s*|\nAnswer:\s*$','',s); m_=lambda s:re.sub(r'^Problem:\s*|\s*Solution:\s*$','',s)
POOL=dict(gsm=[dict(p=q(i['q'])+'\nPut the final number after ####.',g=i['gold'],k='gsm') for i in tr['gsm8k_tr']],math=[dict(p=m_(i['q'])+'\nPut the final answer in \\boxed{}.',g=i['gold'],k='math') for i in tr['math500_tr']],**{'if':[dict(p=x['p'],c=x['c'],k='if') for x in dp]})
def _rows(name, n):
    out = []
    with open(f'{PT}/{name}.jsonl') as f:
        for l in f:
            out.append(json.loads(l))
    random.Random(9).shuffle(out)
    return out[:n]
_seen = set()
POOL['pmath'] = []
for _r in _rows('math', 200000):
    _k = ' '.join(_r['prompt'].lower().split())
    if _k not in _seen and _r.get('final_answer') not in (None, ''):
        _seen.add(_k); POOL['pmath'].append(dict(p=_r['prompt'].strip() + '\nPut the final answer in \\boxed{}.', g=str(_r['final_answer']), k='pmath'))
POOL['code'] = [dict(p=_r['prompt'].strip(), tests=_r['tests'], k='code') for _r in _rows('coder', 60000) if _r.get('tests')]
EXEC = mp.get_context('fork').Pool(16)   # created before CUDA starts, so fork is safe
def code_of(t):
    b = CODE_FENCE.findall(t)
    return b[-1] if b else ''
W={k:float(v) for k,v in (z.split('=') for z in a.mix.split(','))}; names=list(W); pr=np.array([W[n] for n in names]); pr/=pr.sum(); rng=random.Random(20261105); nr=np.random.default_rng(5); print({k:len(v) for k,v in POOL.items()},flush=True)
def final(t):
    i=t.rfind('</think>'); return t[i+8:] if i>=0 else t
def reward(t,x,L):
    if a.think and '</think>' not in t: return 0.,0
    f=final(t)
    if x['k']=='gsm':
        n=re.findall(r'-?\d[\d,]*\.?\d*',f.split('####')[-1]); v=K._num(n[-1]) if n else None; b=K._num(x['g']); r=float(v is not None and b is not None and abs(v-b)<1e-6*max(1,abs(b)))
    elif x['k']=='math': r=float(K.math_norm(K.last_boxed(f) or '')==K.math_norm(x['g']))
    elif x['k']=='pmath': r=float('\\boxed' in f and same_math_answer(f,x['g']))
    elif x['k']=='code': r=float(CODE_PASS.get(t,False))
    else: c=check(f,x['c']); r=.5*c/len(x['c'])+.5*float(c==len(x['c']))
    ok=r
    if rep(t): r-=.5
    if L>=a.max_new-2: r-=.25
    return r,ok
M=UF.Native(a.ckpt,256,1400000,False,16,True); m,c=M.m,M.c; K.Attn.forward=backend.fa4_forward; enc=M.enc.encode_ordinary; E=K.EOT
for n,p in m.named_parameters(): p.requires_grad_(not any(k in n for k in ('router','emb.','head.')))
P=[p for p in m.parameters() if p.requires_grad]; opt=torch.optim.AdamW(P,lr=a.lr,betas=(.9,.95),weight_decay=0,fused=True); g=torch.Generator(device='cuda').manual_seed(11); L=open(a.out+'/log.jsonl','a'); samp=dict(T=a.T,p=.98)
def sync():
    with torch.no_grad():
        for p,sh in M.shadow.refresh: sh.copy_(p)
def lp(seqs):
    T=(max(len(p)+len(y) for p,y in seqs)+127)//128*128; n=len(seqs); arr=np.full((n,T),E,np.int64); mk=np.zeros((n,T),bool)
    for i,(p,y) in enumerate(seqs): arr[i,:len(p)+len(y)]=p+y; mk[i,len(p):len(p)+len(y)]=True
    x=torch.from_numpy(arr).cuda(); mask=torch.from_numpy(mk).cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16): h=m.hidden(x,backend.masks_from_cpu(arr,c))
    prev=torch.zeros_like(mask); prev[:,:-1]=mask[:,1:]; row=mask.nonzero()[:,0]; tg=x[mask]; hs=h[prev]; out=[]
    for i in range(0,hs.shape[0],2048):
        lg=F.linear(hs[i:i+2048].float(),m.head.weight.float())
        if c.softcap: lg=c.softcap*torch.tanh(lg/c.softcap)
        out.append(lg.log_softmax(-1).gather(1,tg[i:i+2048,None])[:,0])
    return torch.zeros(n,device='cuda').index_add_(0,row,torch.cat(out))
t0=time.time()
for st in range(1,a.steps+1):
    f=min(1,st/10)
    for gr in opt.param_groups: gr['lr']=a.lr*f
    X=[rng.choice(POOL[names[int(nr.choice(len(names),p=pr))]]) for _ in range(a.B)]; pm=['Question: '+x['p']+'\nAnswer:' for x in X]; t1=time.time()
    o=S.generate(M,[p for p in pm for _ in range(a.G)],['\n\nQuestion:'],a.max_new,samp,g); tg=time.time()-t1; D=[];R=[];acc=[];ln=[];rp=0;kept=0
    CODE_PASS={}
    _jobs=[o[i*a.G+j] for i,x in enumerate(X) if x['k']=='code' for j in range(a.G)]
    _xs=[x for x in X if x['k']=='code' for _ in range(a.G)]
    if _jobs:
        _lines=[json.dumps(dict(uid=str(n),code=code_of(t),tests=x['tests'])) for n,(t,x) in enumerate(zip(_jobs,_xs))]
        for (_u,_s),t in zip(EXEC.map(pt_exec.run,_lines),_jobs): CODE_PASS[t]=_s=='pass'
    for i,x in enumerate(X):
        rs=[]
        for j in range(a.G):
            t=o[i*a.G+j]; y=enc(t); r,ok=reward(t,x,len(y)); rs.append(r); acc.append(ok); ln.append(len(y)); rp+=rep(t)
        rs=np.array(rs); ad=rs-rs.mean(); R.append(rs.mean())
        if np.abs(ad).max()<1e-6: continue
        kept+=1; P_=[E]+enc(pm[i])
        for j in range(a.G):
            t=o[i*a.G+j]; y=enc(t)[:a.max_new]; y=y+[E] if len(y)<a.max_new-2 else y
            if y: D.append((P_[-1500:],y,float(ad[j])))
    if not D: continue
    tot=sum(len(d[1]) for d in D); D.sort(key=lambda d:len(d[0])+len(d[1])); lo=0
    for i in range(0,len(D),a.micro):
        b=D[i:i+a.micro]; s=lp([(d[0],d[1]) for d in b]); adv=torch.tensor([d[2] for d in b],device='cuda'); l=-(adv*s).sum()/tot; l.backward(); lo+=l.item()
    gn=torch.nn.utils.clip_grad_norm_(P,1.)
    if torch.isfinite(gn): opt.step(); sync()
    opt.zero_grad(set_to_none=True); e=dict(step=st,reward=round(float(np.mean(R)),3),acc=round(float(np.mean(acc)),3),kept=kept,len=int(np.mean(ln)),rep=round(rp/len(o),3),gn=round(float(gn),2),loss=round(lo,4),gen_s=round(tg),sec=round(time.time()-t0)); print(json.dumps(e),flush=True); L.write(json.dumps(e)+'\n'); L.flush()
    if st%a.save_every==0 or st==a.steps:
        st_=torch.load(a.ckpt,map_location='cpu',mmap=True,weights_only=False); torch.save(dict(model={k:v.cpu() for k,v in m.state_dict().items()},cfg=st_['cfg'],rope=st_.get('rope'),step=st,mode='grpo'),a.out+f'/step{st}.tmp'); os.replace(a.out+f'/step{st}.tmp',a.out+f'/step{st}.pt')
print('GRPO_DONE',flush=True)
