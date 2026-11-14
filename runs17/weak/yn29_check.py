import os,json,collections,re,glob
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
from huggingface_hub import hf_hub_download, list_repo_files
import pyarrow.parquet as pq
L='/opt/t18/weak/hf'
fs=[f for f in list_repo_files('hotpotqa/hotpot_qa',repo_type='dataset') if f.startswith('distractor/train')]
c=collections.Counter(); ty=collections.Counter()
for f in fs:
    p=hf_hub_download('hotpotqa/hotpot_qa',f,repo_type='dataset',local_dir=L)
    t=pq.read_table(p,columns=['answer','type']).to_pylist()
    for r in t:
        a=r['answer'].strip().lower(); c['n']+=1
        if a in('yes','no'): c[a]+=1; ty[(r['type'],a)]+=1
print('HotpotQA distractor train:',dict(c),dict(ty), 'yes share among yes/no = %.1f%%'%(100*c['yes']/(c['yes']+c['no'])))
# SlimOrca
fs=[f for f in list_repo_files('Open-Orca/SlimOrca',repo_type='dataset') if f.endswith('.jsonl')]
p=hf_hub_download('Open-Orca/SlimOrca',fs[0],repo_type='dataset',local_dir=L)
c=collections.Counter()
for line in open(p):
    m={x['from']:x['value'] for x in json.loads(line)['conversations']}
    h,g=m.get('human','').strip(),m.get('gpt','').strip()
    if len(h)<600 or len(g)<80: continue
    c['kept']+=1
    w=re.match(r'\W*(\w+)',g); w=w.group(1).lower() if w else ''
    if w in('yes','no'): c[w]+=1
    # final-answer yes/no
    m2=re.search(r'(?i)\b(answer|so|therefore)[^.\n]{0,20}\b(yes|no)\b[^\n]{0,3}$',g)
    if m2: c['final_'+m2.group(2).lower()]+=1
print('SlimOrca (rc_orca27 filters):',dict(c))
