import os,json,collections,subprocess,re,random,statistics
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
from huggingface_hub import HfApi, hf_hub_download
api=HfApi(); R='allenai/dolma3_dolmino_mix-100B-1125'; L='/opt/t18/weak/hf_rep'
def grams(t,n):
    w=t.split(); return collections.Counter(tuple(w[i:i+n]) for i in range(len(w)-n))
def strict_loop(t):          # a 20-word span repeated >= 3 times
    g=grams(t,20); return bool(g) and g.most_common(1)[0][1]>=3
def sent_rep(t):             # one sentence (>= 8 words) repeated >= 3 times
    ss=[s.strip() for s in re.split(r'(?<=[.!?])\s+',t) if len(s.split())>=8]; c=collections.Counter(ss); return bool(c) and c.most_common(1)[0][1]>=3
for nm,ing in (('gen_reason','general_reasoning_mix'),('flan','dolmino_1-flan'),('crane_math','cranemath')):
    fs=sorted(f.path for f in api.list_repo_tree(R,path_in_repo=f'data/ingredient1-{ing}',repo_type='dataset',recursive=True) if f.path.endswith(('.zst','.gz','.jsonl')))
    p=hf_hub_download(R,fs[1],repo_type='dataset',local_dir=L)
    pr=subprocess.Popen(['zstd','-dc',p] if p.endswith('.zst') else ['gzip','-dc',p],stdout=subprocess.PIPE,text=True); T=[]
    for line in pr.stdout:
        T.append(json.loads(line)['text'])
        if len(T)>=2000: break
    pr.kill(); os.remove(p); n=len(T)
    lens=[len(t.split()) for t in T]
    print(f'{nm}: docs={n} median words={statistics.median(lens):.0f} 20gram_x3={100*sum(map(strict_loop,T))/n:.1f}% sentence_x3={100*sum(map(sent_rep,T))/n:.1f}% "Wait" per doc={sum(t.count("Wait") for t in T)/n:.1f}',flush=True)
    random.seed(1)
    for t in random.sample([t for t in T if sent_rep(t)] or T,1):
        ss=[s.strip() for s in re.split(r'(?<=[.!?])\s+',t) if len(s.split())>=8]; c=collections.Counter(ss).most_common(1)
        print('   repeated sentence:',c[0][0][:200],'x',c[0][1]); print('   doc start:',t[:500].replace('\n',' / '))
