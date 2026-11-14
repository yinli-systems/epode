# calibration for life29: per-topic DCLM-fasttext quantiles among kept formats, yield estimate, url check
import os,json,collections,subprocess,numpy as np
from concurrent.futures import ThreadPoolExecutor
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
from huggingface_hub import hf_hub_download
L='/opt/t18/weak/hf'; R='WebOrganizer/Corpus-200B'
TOP={8:'Fashion & Beauty',10:'Food & Dining',14:'Home & Hobbies',7:'Social Life',21:'Sports & Fitness',23:'Travel',22:'Transportation',12:'Health'}
FMT={22:'Tutorial',15:'Personal Blog',7:'Knowledge Article',11:'Nonfiction Writing',17:'Q&A Forum',5:'FAQ',9:'Listicle',2:'Creative Writing',21:'Audio Transcript'}
def get(i):
    sh=f'CC_shard_{i:08d}_processed'; o={}
    for k,f in (('T',f'domains_topics/{sh}__choice.npy'),('F',f'domains_formats/{sh}__choice.npy'),('D',f'scores_dclm-fasttext/{sh}.npy'),('E',f'scores_fineweb-edu/{sh}.npy'),('N',f'tokens/{sh}.npy')):
        o[k]=np.load(hf_hub_download(R,f,repo_type='dataset',local_dir=L))
    return o
with ThreadPoolExecutor(16) as ex: S=list(ex.map(get,range(100,140)))
A={k:np.concatenate([s[k] for s in S]) for k in 'TFDEN'}
T,F,D,E,N=A['T'],A['F'],A['D'],A['E'],A['N']
tot=N.sum(); print('calib shards 100-139 docs',len(T),'tokens',int(tot))
fm=np.isin(F,list(FMT)); thr={}; kept=np.zeros(len(T),bool)
print(f"{'topic':20s} tok%  fmt_kept%  q65(D)  q40(D)")
for t,nm in TOP.items():
    m=(T==t)&fm; d=D[m]; q65=float(np.quantile(d,0.65)); q40=float(np.quantile(d,0.40)); thr[t]=(q65,q40)
    k=(T==t)&fm&(((F!=22)&(D>=q65))|((F==22)&(D>=q40))); kept|=k
    print(f"{nm:20s} {100*N[T==t].sum()/tot:4.1f}  {100*N[m].sum()/max(1,N[T==t].sum()):5.1f}  {q65:.4f} {q40:.4f}  kept_tok%={100*N[k].sum()/tot:.2f}")
print('total kept tokens %.2f%% of raw -> per shard %.2fM NeoX tokens'%(100*N[kept].sum()/tot, N[kept].sum()/40/1e6))
print('kept by format',{FMT[f]:round(100*N[kept&(F==f)].sum()/N[kept].sum(),1) for f in FMT})
print('kept by topic',{TOP[t]:round(100*N[kept&(T==t)].sum()/N[kept].sum(),1) for t in TOP})
print('kept fineweb-edu>=2.5 share %.1f%%'%(100*N[kept&(E>=2.5)].sum()/N[kept].sum()))
json.dump({str(k):v for k,v in thr.items()},open('/opt/t18/weak/life29_thr.json','w'))
# our effective web topic mix: fwedu (edu>=3 / >=4) and dclm top10%
dq=np.quantile(D,0.9)
for nm,m,w in (('fwedu13 (edu>=3)',E>=2.5,0.0945),('fwedu4 (edu>=4)',E>=3.5,0.0911),('dclm top10%',D>=dq,0.1355)):
    print(nm,{TOP[t]:round(100*N[m&(T==t)].sum()/N[m].sum(),2) for t in TOP})
print('raw web',{TOP[t]:round(100*N[T==t].sum()/tot,2) for t in TOP})
