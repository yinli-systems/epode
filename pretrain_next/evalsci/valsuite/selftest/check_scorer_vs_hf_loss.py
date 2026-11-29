import sys, json, gzip, math, torch
sys.path.insert(0, '/opt/pretrain_next/evalsci/valsuite')
torch.set_num_threads(8)
import score_valsuite as SV
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
tk = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json')
m = LlamaForCausalLM.from_pretrained('/opt/pretrain_next/evalsci/valsuite/selftest/tiny_s240').eval()
S = SV.Scorer(m, lambda s: tk.encode(s, add_special_tokens=False).ids, lambda i: tk.decode(i), 0, 9, 'cpu', 2048, 8192, head=m.lm_head, body=m.model)
with gzip.open('/workspace/saga_data_v2_20261125/raw/doab/doab-0001.json.gz', 'rt') as f:
    t = json.loads(f.readline())['text'][5000:9000]
ids = [0] + S.enc(t)
lp = S.logprobs([ids])[0]
with torch.no_grad():
    x = torch.tensor([ids]); loss = m(input_ids=x, labels=x).loss
print('scorer nats/tok', -lp.mean(), 'hf loss', float(loss), 'bpb', -lp.sum()/(len(t.encode())*math.log(2)))
held = [json.loads(l) for l in open('/opt/pretrain_next/evalsci/valsuite/suite_v1/lm/books_en.b1k.jsonl')][:5]
for r in held:
    ids=[0]+S.enc(r['text']); lp=S.logprobs([ids])[0]; print('held', round(-lp.mean(),3), len(ids), round(-lp.sum()/(len(r['text'].encode())*math.log(2)),3))
