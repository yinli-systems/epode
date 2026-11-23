"""Durable checkpoint publishing and exact take4 migration metadata."""
import json, os, tempfile, copy
from pathlib import Path
import torch


def restore_muon_buffers(optimizer, state_dict):
    """Restore BF16 momentum without Optimizer.load_state_dict's parameter cast.

    Generic optimizer loading casts floating state to the FP32 parameter dtype.
    Muon deliberately stores its momentum in BF16; preserve saved values/dtype.
    """
    for live, saved in zip(optimizer.param_groups, state_dict['param_groups'], strict=True):
        for param, key in zip(live['params'], saved['params'], strict=True):
            buf = state_dict['state'].get(key, {}).get('buf')
            if buf is not None:
                if buf.dtype != torch.bfloat16 or buf.shape != param.shape:
                    raise ValueError('Invalid Muon momentum buffer in checkpoint')
                optimizer.state[param]['buf'] = buf.detach().to(device=param.device, copy=True)


def atomic_save(payload, filename):
    """Publish only after a complete file and durable directory entry exist.

    Never remove the prior checkpoint to make room for the new one.
    """
    path=Path(filename)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            torch.save(payload,stream)
            stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,path)
        directory=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(directory)
        finally:os.close(directory)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def legacy_metadata(archive, worker, round_index, step, tokens_per_step):
    """Infer pending local tokens and worker-specific ratio from exact exchange receipts.

    Never infer from rounded dashboard values. Node-lead compression residual must
    be reconstructed separately; this migration is initially for non-lead w4.
    """
    archive=Path(archive)
    integrated=0
    last=None
    for r in range(round_index+1):
        nodes=[json.loads((archive/f'r{r:06d}_n{n}.json').read_text()) for n in range(3)]
        ids=[]
        for node,m in enumerate(nodes):
            assert m.get('round',r)==r and m.get('node',node)==node
            assert sum(m['workers'].values())==m['tokens'] and all(t>0 for t in m['workers'].values())
            ids.extend(m['workers'])
        assert len(ids)==len(set(ids)), 'duplicate worker in exchange receipts'
        own=[float(m['workers'][str(worker)]) for m in nodes if str(worker) in m['workers']]
        assert len(own)==1 and own[0]>0, (r,worker,own)
        integrated+=own[0]
        last=sum(float(m['tokens']) for m in nodes)/own[0]
    consumed=step*tokens_per_step
    remaining=consumed-integrated
    assert remaining>=0 and remaining%tokens_per_step==0,(consumed,integrated)
    return dict(schema=1,worker_id=worker,checkpoint_step=step,outer_round=round_index,
                consumed_tokens=consumed,round_tokens=remaining,ratio=last,
                source='exact archived take4 node metadata',node_residual=None)


def cpu_snapshot(value):
    """Detach a recursive state from live tensors before background serialization.

    Synchronous device-to-host copies deliberately finish before the next optimizer
    step; all CPU tensors and containers are copied too (LRs/counters mutate).
    """
    if isinstance(value,torch.Tensor):return value.detach().to(device='cpu',copy=True)
    if isinstance(value,dict):
        result=copy.copy(value)
        for k,v in value.items():result[k]=cpu_snapshot(v)
        if hasattr(value,'_metadata'):result._metadata=copy.deepcopy(value._metadata)
        return result
    if isinstance(value,list):return [cpu_snapshot(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_snapshot(v) for v in value)
    return value


class CheckpointWriter:
    """One bounded background save; previous committed checkpoint stays valid."""
    def __init__(self):
        import threading
        self.thread=None;self.error=None;self.done=threading.Event();self.result=None
    def submit(self,files,retire=()):
        import threading,time,traceback
        self.wait()
        # Eager immutable snapshot is the correctness boundary.
        start=time.perf_counter()
        frozen=[(cpu_snapshot(payload),path) for payload,path in files]
        copy_seconds=time.perf_counter()-start
        self.done.clear();self.result=None
        def write():
            try:
                begin=time.perf_counter()
                for payload,path in frozen:atomic_save(payload,path)
                for old in retire:
                    try:os.remove(old)
                    except FileNotFoundError:pass
                self.result=dict(snapshot_seconds=copy_seconds,write_seconds=time.perf_counter()-begin,files=[str(p) for _,p in frozen])
            except BaseException:self.error=traceback.format_exc()
            finally:self.done.set()
        self.thread=threading.Thread(target=write,daemon=True);self.thread.start()
        return copy_seconds
    def check(self):
        if self.error:raise RuntimeError('Video Model checkpoint failed:\n'+self.error)
    def wait(self):
        if self.thread is not None:self.thread.join()
        self.check()
