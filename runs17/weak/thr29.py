import os,json,numpy as np
L='/opt/t18/weak/hf'
def ld(f): return np.load(f'{L}/{f}')
A={k:[] for k in 'TFDN'}
for i in range(100,140):
    sh=f'CC_shard_{i:08d}_processed'
    A['T'].append(ld(f'domains_topics/{sh}__choice.npy')); A['F'].append(ld(f'domains_formats/{sh}__choice.npy'))
    A['D'].append(ld(f'scores_dclm-fasttext/{sh}.npy')); A['N'].append(ld(f'tokens/{sh}.npy'))
T,F,D,N=[np.concatenate(A[k]) for k in 'TFDN']; tot=N.sum()
TOP={8:'Fashion & Beauty',10:'Food & Dining',14:'Home & Hobbies',7:'Social Life',21:'Sports & Fitness',23:'Travel',22:'Transportation',12:'Health'}
GEN={7,11,17,5,21}   # knowledge, nonfiction, Q&A, FAQ, listicle, creative, transcript
thr={}; kept=np.zeros(len(T),bool)
for t in TOP:
    m=(T==t)&np.isin(F,list(GEN|{22,15,9}))
    thr[t]={'q40':float(np.quantile(D[m],.4)),'q65':float(np.quantile(D[m],.65)),'q80':float(np.quantile(D[m],.8)),'q85':float(np.quantile(D[m],.85)),'q90':float(np.quantile(D[m],.9)),'q75':float(np.quantile(D[m],.75))}
    if t==12: k=np.zeros(len(T),bool)
    else: k=(T==t)&(((F==22)&(D>=thr[t]['q75']))|(np.isin(F,list(GEN))&(D>=thr[t]['q65']))|(np.isin(F,[15,9])&(D>=thr[t]['q90'])))
    kept|=k
print('kept %.2f%% of raw, per shard %.2fM'%(100*N[kept].sum()/tot,N[kept].sum()/40/1e6))
FM={22:'Tutorial',15:'Personal Blog',7:'Knowledge Article',11:'Nonfiction',17:'Q&A',5:'FAQ',9:'Listicle',2:'Creative',21:'Transcript'}
print('by format',{FM[f]:round(100*N[kept&(F==f)].sum()/N[kept].sum(),1) for f in FM})
print('by topic',{TOP[t]:round(100*N[kept&(T==t)].sum()/N[kept].sum(),1) for t in TOP})
json.dump({str(k):v for k,v in thr.items()},open('/opt/t18/weak/life29_thr.json','w'),indent=1)
