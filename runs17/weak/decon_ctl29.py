import os,sys,json,re,random,subprocess,numpy as np
os.makedirs('/opt/t18/weak/kf',exist_ok=True)
if not os.path.exists('/opt/t18/weak/kf/decon'): os.symlink('/opt/kfdecon','/opt/t18/weak/kf/decon')
os.environ['KF19_ROOT']='/opt/t18/weak/kf'; os.environ['KF19_TOK']='/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json'
sys.path.insert(0,'/opt/keyframe-v12-20261106'); import data19 as D
dec=D.Decon(); print('decon sets',[len(s[0]) for s in dec.sets],'items',[int(s[1].max())+1 for s in dec.sets])
def pre(t):
    t=t.strip().replace(" [title]",". "); t=re.sub("\\[.*?\\]","",t); return t.replace("  "," ")
docs={}
for l in open('/opt/t18/avg8q/res_avg_27000/avg8/hellaswag.samples.jsonl'):
    d=json.loads(l); doc=d['doc'] if isinstance(d['doc'],dict) else json.loads(d['doc']); docs.setdefault(d['task'],[]).append(doc)
random.seed(0)
filler="This is a general paragraph about many different things that people do every day in their homes and at work. "*3
def test(name,texts):
    encs=[np.asarray(e.ids,dtype=np.uint32) for e in D.tok().encode_batch(texts,add_special_tokens=False)]
    h=dec.hits(encs); print(f'{name:40s} n={len(texts)} hit={100*h.mean():.1f}%')
hs=random.sample(docs['hellaswag'],400)
test('hellaswag val ctx+gold',[pre(d['activity_label']+': '+d['ctx'])+' '+pre(d['endings'][int(d['label'])]) for d in hs])
test('hellaswag val ctx+gold inside filler',[filler+pre(d['ctx'])+' '+pre(d['endings'][int(d['label'])])+' '+filler for d in hs])
test('hellaswag val ctx only',[pre(d['ctx']) for d in hs])
test('piqa val goal+sol',[d['goal']+' '+d['sol%d'%(d['label']+1)] for d in random.sample(docs['piqa'],300)])
test('winogrande dev sentence',[d['sentence'] for d in random.sample(docs['winogrande'],300)])
test('boolq val passage',[d['passage'] for d in random.sample(docs['boolq'],300)])
test('obqa test q',[d['question_stem']+' '+' '.join(d['choices']['text']) for d in docs['openbookqa'][:300]])
# negative: WebOrganizer shard 0 docs
p='/opt/t18/weak/hf/documents/CC_shard_00000000_processed.jsonl.zst'
pr=subprocess.Popen(['zstd','-dc',p],stdout=subprocess.PIPE,text=True); web=[]
for i,line in enumerate(pr.stdout):
    if i%10==0: web.append(json.loads(line)['text'])
    if len(web)>=1000: break
pr.kill()
test('negative: raw web docs',web)
