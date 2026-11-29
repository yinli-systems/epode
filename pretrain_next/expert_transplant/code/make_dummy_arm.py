#!/usr/bin/env python3
"""Smoke-test arm (not an experiment arm): layer 11, random 'qwen'-mode experts and router, identity-ish adapters."""
import torch
g = torch.Generator().manual_seed(0); d = 2048
arm = dict(kind='dummy', layer=11, W_in=torch.eye(d), b_in=torch.zeros(d), W_out=torch.eye(d) * 0.05,
           gate=dict(mode='qwen', rows_all=torch.randn(128, d, generator=g) * 0.02, sel=list(range(8)), top_k=8),
           w13=(torch.randn(8, 1536, d, generator=g) * 0.02).bfloat16(), w2=(torch.randn(8, d, 768, generator=g) * 0.02).bfloat16(), note='smoke')
torch.save(arm, '/opt/pretrain_next/expert_transplant/data/arm_dummy.pt')
