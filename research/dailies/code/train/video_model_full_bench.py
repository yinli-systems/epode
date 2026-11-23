"""Full optimizer-step A/B from the same checkpoint and exact same data cursor.

No exchange traffic, no writes to the live run, no training checkpoint changes.
Includes all microbatches, mask building, backward, clipping, optimizers and bias
updates. Steady and whole-experiment throughput are separately recorded.
"""
import argparse,contextlib,importlib,json,os,statistics,time
from pathlib import Path
import torch
p=argparse.ArgumentParser()
for name in ['ckpt','data','val','output']:p.add_argument('--'+name,required=True)
p.add_argument('--module',default='keyframe_train_take4')
p.add_argument('--steps',type=int,default=12)
p.add_argument('--warmup_steps',type=int,default=3)
p.add_argument('--micro_bs',type=int,default=4)
p.add_argument('--accum',type=int,default=32)
p.add_argument('--data_rank',type=int,default=2)
p.add_argument('--data_world',type=int,default=3)
p.add_argument('--compile_mode',default='default')
p.add_argument('--ce_backend',default='baseline')
p.add_argument('--ce_chunk',type=int,default=4096)
p.add_argument('--route_kernels',action='store_true')
p.add_argument('--pinned_loader',action='store_true')
p.add_argument('--zero_grad_none',action='store_true')
p.add_argument('--profile',action='store_true')
a=p.parse_args();boot=time.time();kt=importlib.import_module(a.module)
torch.set_num_threads(16);torch.backends.cuda.matmul.allow_tf32=True
if hasattr(kt,'PERF'):kt.PERF.update(ce_backend=a.ce_backend,ce_chunk=a.ce_chunk,route_kernels=a.route_kernels,pinned_loader=a.pinned_loader)
# CPU-mapped loading prevents an extra full GPU copy at resume.
sd=torch.load(a.ckpt,map_location='cpu',mmap=True,weights_only=False)
c=kt.Cfg(**sd['cfg']);model=kt.Model(c).cuda();model.load_state_dict(sd['model'])
for block in model.blocks:block.compile(dynamic=False,mode=a.compile_mode)
muon,adam,nowd=[],[],[]
for name,param in model.named_parameters():
    if name.startswith(('emb','head')):continue
    (muon if param.ndim>=2 and not name.endswith('router') else adam if param.ndim>=2 else nowd).append(param)
om=kt.Muon(muon,lr=.001)
oa=torch.optim.AdamW([dict(params=[model.emb.weight],lr=.005,weight_decay=0.),dict(params=[model.head.weight],lr=.001,weight_decay=.1),dict(params=adam,lr=.0001,weight_decay=0.),dict(params=nowd,lr=.001,weight_decay=0.)],betas=(.9,.95),eps=1e-10,fused=True)
om.load_state_dict(sd['opt_muon']);oa.load_state_dict(sd['opt_adam'])
# Apply the same checkpoint loading repair to both variants; no optimizer math changes.
from video_model_runtime import restore_muon_buffers
restore_muon_buffers(om, sd['opt_muon'])
start_step=sd['step'];loader=kt.Loader(a.data,a.micro_bs,c.seq,a.data_rank,a.data_world,sd['loader'])
start_loader=loader.state();del sd
moes=[b.ffn for b in model.blocks if b.is_moe]
rec=dict(config=vars(a),start_step=start_step,start_loader=start_loader,steps=[],torch_version=torch.__version__,gpu=torch.cuda.get_device_name())
tokens=a.micro_bs*c.seq*a.accum

def train_step(index):
    step=start_step+index
    for group in om.param_groups+oa.param_groups:group['lr']=group['base_lr']*min(1.,(step+1)/500)
    for group in om.param_groups:group['momentum']=.85+.1*min(1.,step/300)
    loss_acc=torch.zeros((),device='cuda')
    for _ in range(a.accum):
        with torch.profiler.record_function('video_model/data_and_masks'):
            x,y=loader.next();masks=kt.make_masks(x,c)
        with torch.profiler.record_function('video_model/forward'),torch.autocast('cuda',dtype=torch.bfloat16):
            loss,aux=model(x,y,masks)
        with torch.profiler.record_function('video_model/backward'):((loss+aux)/a.accum).backward()
        loss_acc+=loss.detach()/a.accum
    with torch.profiler.record_function('video_model/optimizer'):
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        om.step();oa.step();om.zero_grad(set_to_none=a.zero_grad_none);oa.zero_grad(set_to_none=a.zero_grad_none)
    with torch.no_grad():
        for m in moes:
            m.bias.add_(2e-3*torch.sign(m.load.mean()-m.load));m.load.zero_()
    return float(loss_acc),float(norm)

for index in range(a.steps+a.warmup_steps):
    torch.cuda.synchronize();st=time.perf_counter();loss,norm=train_step(index);torch.cuda.synchronize()
    item=dict(index=index,step=start_step+index+1,seconds=time.perf_counter()-st,loss=loss,grad_norm=norm)
    rec['steps'].append(item);print(json.dumps(item),flush=True)
    json.dump(rec,open(a.output+'.tmp','w'),indent=2);os.replace(a.output+'.tmp',a.output)
steady=rec['steps'][a.warmup_steps:];rec['steady_tok_s']=tokens*len(steady)/sum(r['seconds'] for r in steady)
rec['median_step_s']=statistics.median(r['seconds'] for r in steady)
rec['experiment_e2e_tok_s']=tokens*len(rec['steps'])/(time.time()-boot)
rec['peak_GB']=torch.cuda.max_memory_allocated()/1e9
n_total=sum(p.numel() for p in model.parameters())
n_active=n_total-sum((b.ffn.w13.numel()+b.ffn.w2.numel())*(c.n_exp-c.top_k)//c.n_exp for b in model.blocks if b.is_moe)-model.emb.weight.numel()
n_glob=sum(b.is_global for b in model.blocks)
fpt=6*n_active+12*c.n_head*c.head_dim*(n_glob*c.seq/2+(c.n_layer-n_glob)*min(c.window,c.seq/2))
peak=989e12 if '80GB HBM3' in rec['gpu'] or 'SXM' in rec['gpu'] else 835e12
rec['flops_per_token']=fpt;rec['mfu']=rec['steady_tok_s']*fpt/peak
if a.profile:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        train_step(a.steps+a.warmup_steps);torch.cuda.synchronize()
    prof.export_chrome_trace(a.output+'.trace.json')
    Path(a.output+'.profile.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=80))
    rec['profile_extra_training_steps']=1
# Fixed evaluation token windows: identical across variants.
val=kt.load_val(a.val,a.micro_bs*c.seq,2);per={}
model.eval()
with torch.no_grad():
    for name,values in val.items():
        losses=[];nt=a.micro_bs*c.seq
        for i in range((len(values)-1)//nt):
            batch=torch.from_numpy(values[i*nt:(i+1)*nt+1].astype('int64')).cuda()
            x,y=batch[:-1].view(a.micro_bs,c.seq),batch[1:].view(a.micro_bs,c.seq)
            with torch.autocast('cuda',dtype=torch.bfloat16):l,_=model(x,y,kt.make_masks(x,c))
            losses.append(float(l))
        per[name]=statistics.mean(losses)
rec['validation']=per;rec['val_loss']=statistics.mean(per.values())
rec['end_loader']=loader.state();rec['total_wall_s']=time.time()-boot
json.dump(rec,open(a.output+'.tmp','w'),indent=2);os.replace(a.output+'.tmp',a.output)
print(json.dumps({k:rec[k] for k in ['steady_tok_s','median_step_s','mfu','peak_GB','val_loss','total_wall_s']}),flush=True)
