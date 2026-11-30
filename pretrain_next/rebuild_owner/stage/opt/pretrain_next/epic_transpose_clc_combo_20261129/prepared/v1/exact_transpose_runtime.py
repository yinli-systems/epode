"""Isolated owner-refresh replacement; original runtime/math/lifecycle are inherited.
RECOVERED 2026-11-30 byte-for-byte from the records (2710 chars); only TRANSPOSE_SHA changed to the rebuilt transpose_quant_v1.py."""
from pathlib import Path
import hashlib,importlib.util,sys
import torch
import owner_cache_backend as OCB

OWNER=Path("/opt/pretrain_next/epic_owner_cache_20261129/versions/v4/owner_cache_backend.py")
OWNER_SHA="90bfc93ad2227a913e2ed392e3b110f9d0ab20404e8778734951494028998edf"
TRANSPOSE=Path("/opt/pretrain_next/epic_transpose_quant_20261129/transpose_quant_v1.py")
TRANSPOSE_SHA="1348ad8fa35028cfbd171de5c47323eb3ca076f17bfedb1059137f4c1faa65f2"
SUPPORTED_SHAPES=frozenset({(44,2816,3072),(44,3072,1408)})
TILE="i32_o256_w8"
require=OCB.require
require(Path(OCB.__file__).resolve()==OWNER and hashlib.sha256(OWNER.read_bytes()).hexdigest()==OWNER_SHA,
        "exact_transpose_owner_origin")
_loaded_transpose=None

def _get_transpose_module():
    global _loaded_transpose
    if _loaded_transpose is None:
        require(hashlib.sha256(TRANSPOSE.read_bytes()).hexdigest()==TRANSPOSE_SHA,"transpose_source_changed")
        name="_frozen_epic_transpose_quant_v1"
        module=sys.modules.get(name)
        if module is None:
            spec=importlib.util.spec_from_file_location(name,TRANSPOSE)
            module=importlib.util.module_from_spec(spec)
            sys.modules[name]=module
            try:spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(name,None);raise
        require(Path(module.__file__).resolve()==TRANSPOSE,"transpose_import_origin")
        _loaded_transpose=module
    return _loaded_transpose

def uses_fused_shape(shape):
    return tuple(shape) in SUPPORTED_SHAPES

class ExactTransposeRuntime(OCB.ProductionRuntime):
    def _transpose_pair(self,w,e,o,i):
        if uses_fused_shape(w.shape):
            return _get_transpose_module().quant_transpose(w,tile=TILE)
        # Unknown shapes retain the exact original allocating operator.
        wt=w.transpose(1,2).contiguous()
        return self.M.quant_rows(wt.reshape(e*i,o))

    @torch.no_grad()
    def quantize_into(self,master,bundle):
        self.load()
        require(master.device.type=="cuda","production_runtime_requires_cuda")
        require(master.dtype==torch.float32 and master.is_contiguous(),
                "owner_master_must_be_real_contiguous_fp32")
        q,s,qt,st=bundle
        e,o,i=master.shape
        # Preserve the same FP32-master -> BF16 boundary and forward quantization.
        w=master.detach().to(torch.bfloat16).contiguous()
        a,b=self.M.quant_rows(w.reshape(e*o,i))
        q.copy_(a.view_as(q));s.copy_(b.view_as(s))
        del a,b
        a,b=self._transpose_pair(w,e,o,i)
        qt.copy_(a.view_as(qt));st.copy_(b.view_as(st))
