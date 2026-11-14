import sys,json,time,torch
sys.path[:0]=['/opt/keyframe-v12-20261106','/opt/keyframe-v12-20261106/hf17']
import lm_eval17
from tokenizers import Tokenizer
tok=Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
t0=time.time()
m=lm_eval17.build_direct('/opt/t18/xw23/soup6_21500_26000.f16.pt','/opt/keyframe-v12-20261106/kf7b65_cfg.json')
print('loaded',round(time.time()-t0),'s',flush=True)
P=[
('howto_en',"How to get a red wine stain out of a white shirt\n\n"),
('howto_wikihow',"How to Tie a Tie\n\nTying a tie is a skill every adult should know. Start by draping the tie around your neck so that"),
('everyday',"Every morning before work, I make breakfast for my two kids. First, I"),
('story',"The lighthouse keeper had not seen another person in three weeks. On the morning the supply boat was due, he climbed the stairs and saw"),
('story2',"Mia opened the old suitcase she found in her grandmother's attic. Inside, wrapped in a faded scarf, was"),
('science',"Why is the sky blue? The color of the sky comes from"),
('science2',"Photosynthesis is the process by which plants"),
('fact',"The capital of Australia is"),
('history',"The French Revolution began in 1789 because"),
('zh',"如何在家里做一碗好吃的番茄鸡蛋面？首先，"),
('zh2',"人工智能对未来教育的影响主要体现在以下几个方面。第一，"),
('code_doc','def merge_intervals(intervals):\n    """Merge all overlapping intervals and return the result sorted by start.\n\n    >>> merge_intervals([[1,3],[2,6],[8,10]])\n    [[1, 6], [8, 10]]\n    """\n'),
('commonsense',"Q: If you leave an ice cube on a sunny windowsill for an hour, what happens?\nA:"),
('rewrite',"Rewrite this sentence to be more vivid: \"The man walked into the room.\"\nRewritten:"),
]
@torch.no_grad()
def gen(ids,n,temp):
    ids=torch.tensor([ids],device='cuda'); out=[]
    past=None; x=ids
    for i in range(n):
        try:
            r=m(input_ids=x,past_key_values=past,use_cache=True,logits_to_keep=1); past=r.past_key_values
        except Exception as e:
            r=m(input_ids=torch.cat([ids,torch.tensor([out],device='cuda',dtype=torch.long)],1) if out else ids,logits_to_keep=1); past=None
        lg=r.logits[0,-1].float()
        if temp==0: nt=int(lg.argmax())
        else:
            p=torch.softmax(lg/temp,-1); sp,si=p.sort(descending=True); c=sp.cumsum(0); sp[c-sp>0.9]=0; nt=int(si[torch.multinomial(sp/sp.sum(),1)])
        if nt==0: break
        out.append(nt); x=torch.tensor([[nt]],device='cuda') if past is not None else None
        if past is None: pass
    return out
# cache sanity: greedy with cache vs without for 20 tokens
ids=[0]+tok.encode(P[0][1]).ids
res=[]
torch.manual_seed(0)
for name,p in P:
    ids=[0]+tok.encode(p).ids
    for temp,n in ((0,220),(0.8,160)):
        t=time.time(); o=gen(ids,n,temp); s=tok.decode(o)
        res.append({'name':name,'temp':temp,'prompt':p,'out':s}); print('###',name,'T=',temp,round(time.time()-t,1),'s\n',p+'⟦'+s+'⟧',flush=True)
json.dump(res,open('/opt/t18/weak/gen_soup6.json','w'),ensure_ascii=False,indent=1)
print('DONE',round(time.time()-t0))
