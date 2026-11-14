# repetition-loop rate in raw training sources: share of docs with an 8-word n-gram >= 3 times (the test used on model CoT
# outputs) and with a non-trivial line repeated >= 3 times; first file of each Dolmino ingredient + FineWeb-Edu + DCLM pool
import os,json,collections,subprocess,re,random
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
from huggingface_hub import HfApi, hf_hub_download
api=HfApi(); R='allenai/dolma3_dolmino_mix-100B-1125'; L='/opt/t18/weak/hf_rep'
ING={'crane_math':'cranemath','crane_code':'cranecode','gen_reason':'general_reasoning_mix','synth_qa':'nemotron-synth-qa',
     'wiki_rcqa':'wiki_to_rcqa-part1','tulu_sft':'tulu-3-sft','flan':'dolmino_1-flan','cc_top_social':'common_crawl-high-quality_19_social_life'}
def loopy(t):
    w=t.split()
    if len(w)<40: return False
    g=collections.Counter(tuple(w[i:i+8]) for i in range(len(w)-8)); return g.most_common(1)[0][1]>=3
def linerep(t):
    ls=[l.strip() for l in t.split('\n') if len(l.strip())>=40]; c=collections.Counter(ls); return bool(c) and c.most_common(1)[0][1]>=3
def stats(name,texts):
    n=len(texts); a=sum(map(loopy,texts)); b=sum(map(linerep,texts))
    ex=[t for t in texts if loopy(t)][:1]
    print(f'{name:16s} docs={n:5d} 8gram_x3={100*a/n:5.1f}%  line_x3={100*b/n:5.1f}%',flush=True)
    if ex:
        w=ex[0].split(); g=collections.Counter(tuple(w[i:i+8]) for i in range(len(w)-8)).most_common(1)[0]
        print('    e.g. repeated:',' '.join(g[0]),'x',g[1])
files=[f.path for f in api.list_repo_tree(R,path_in_repo='data',repo_type='dataset')] if False else None
for nm,ing in ING.items():
    try:
        fs=sorted(f.path for f in api.list_repo_tree(R,path_in_repo=f'data/ingredient1-{ing}',repo_type='dataset',recursive=True) if f.path.endswith(('.zst','.gz','.jsonl')))
        p=hf_hub_download(R,fs[0],repo_type='dataset',local_dir=L)
        cmd=['zstd','-dc',p] if p.endswith('.zst') else (['gzip','-dc',p] if p.endswith('.gz') else ['cat',p])
        pr=subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True); T=[]
        for line in pr.stdout:
            T.append(json.loads(line)['text'])
            if len(T)>=3000: break
        pr.kill(); stats(nm,T); os.remove(p)
    except Exception as e: print(nm,'ERR',repr(e)[:200],flush=True)
# natural web baselines
import pyarrow.parquet as pq
p=hf_hub_download('HuggingFaceTB/smollm-corpus','fineweb-edu-dedup/train-00001-of-00234.parquet',repo_type='dataset',local_dir=L)
T=[r['text'] for r in pq.ParquetFile(p).iter_batches(batch_size=3000,columns=['text']).__next__().to_pylist()]; stats('fineweb_edu',T); os.remove(p)
p='/opt/t18/weak/hf/documents/CC_shard_00000000_processed.jsonl.zst'
pr=subprocess.Popen(['zstd','-dc',p],stdout=subprocess.PIPE,text=True); T=[]
for line in pr.stdout:
    T.append(json.loads(line)['text'])
    if len(T)>=3000: break
pr.kill(); stats('dclm_pool_raw',T)
