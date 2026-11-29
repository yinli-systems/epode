"""epic15a19: add Tier-0 MoE health monitors to our copy of train_text13_arch.py (original arch file untouched).
New fields in the 'mon' event (fixed held-out monitor batch, 4 rows x first 512 tokens per MoE layer):
  moe_eff_experts[l]   exp(entropy of top-k assignment counts)  (max = n_exp)
  moe_load_cv[l]       CV of top-k counts on the monitor batch
  moe_dead[l]          experts with zero assignments on the monitor batch (2048 tokens; diagnostic only)
  moe_tok_entropy[l]   mean per-token entropy of normalized sigmoid scores / log(E)
  moe_routed_share[l]  ||routed out||^2 / (||routed||^2 + ||shared||^2)  (energy share, coordinator item 3)
  w_maxrms             per layer max|w|/rms(w) for attn.wo, shared.w2, experts w2 (item 6)
  w_kurtosis           per layer kurtosis of attn.wkv and shared.w2 (audit item d)
  moe_bias_changed_topk[l] fraction of tokens whose top-k set changes because of the balance bias (audit item a)
  act_maxrms[l]        max|x|/rms(x) of the residual stream after each block (item 6)
"""
import sys
p = sys.argv[1]; s = open(p).read()
old_loop = "                    for b in model.blocks:                        # eager b.forward: no compiled-graph hooks, no recompiles\n"
assert s.count(old_loop) == 1
new_loop = ("                    cap_ = {}\n"
            "                    hk_ = [m_.register_forward_hook(lambda mod, inp, outp, i_=i_: cap_.__setitem__(i_, inp[0].detach()[:, :512].reshape(-1, inp[0].shape[-1]))) for i_, m_ in enumerate(moes)]\n"
            "                    amr_ = []\n" + old_loop)
s = s.replace(old_loop, new_loop)
old_act = "                        acts.append(round(float(xx.float().pow(2).mean().sqrt()), 3))\n"
assert s.count(old_act) == 1
s = s.replace(old_act, old_act + "                        xf_ = xx.float(); amr_.append(round(float(xf_.abs().max() / xf_.pow(2).mean().sqrt()), 1))\n")
old_out = "                out['act_rms'] = acts; out['attn_logit_absmax'] = amax\n"
assert s.count(old_out) == 1
new_out = old_out + '''                for h_ in hk_: h_.remove()
                out['act_maxrms'] = amr_
                eff_, cv_, dead_, ten_, rs_, bc_ = [], [], [], [], [], []
                for i_, m_ in enumerate(moes):
                    x_ = cap_[i_].float(); E_n, k_ = c.n_exp, c.top_k
                    sc_ = torch.sigmoid(x_ @ m_.router.float().T); ix_ = torch.topk(sc_ + m_.bias.float(), k_, dim=-1).indices
                    w_ = sc_.gather(-1, ix_); w_ = w_ / w_.sum(-1, keepdim=True)
                    ix0_ = torch.topk(sc_, k_, dim=-1).indices; bc_.append(round(float((ix_.sort(-1).values != ix0_.sort(-1).values).any(-1).float().mean()), 4))
                    cnt_ = torch.bincount(ix_.flatten(), minlength=E_n).float(); pp_ = cnt_ / cnt_.sum()
                    eff_.append(round(float(torch.exp(-(pp_[pp_ > 0] * pp_[pp_ > 0].log()).sum())), 2))
                    cv_.append(round(float(cnt_.std() / cnt_.mean()), 3)); dead_.append(int((cnt_ == 0).sum()))
                    q_ = sc_ / sc_.sum(-1, keepdim=True); ten_.append(round(float((-(q_ * q_.clamp_min(1e-12).log()).sum(-1)).mean() / math.log(E_n)), 4))
                    y_ = torch.zeros_like(x_); xb_ = x_.bfloat16()
                    for e_ in range(E_n):
                        sel_ = (ix_ == e_); rows_ = sel_.any(-1).nonzero().flatten()
                        if rows_.numel() == 0: continue
                        we_ = (w_ * sel_).sum(-1)[rows_]
                        h_ = xb_[rows_] @ m_.w13[e_].bfloat16().T; a_, b_ = h_.chunk(2, -1)
                        y_[rows_] += we_[:, None] * ((F_.silu(a_) * b_) @ m_.w2[e_].bfloat16().T).float()
                    with shadow.on(), torch.autocast('cuda', dtype=torch.bfloat16):
                        sh_ = m_.shared(xb_).float()
                    er_, es_ = float(y_.pow(2).sum()), float(sh_.pow(2).sum())
                    rs_.append(round(er_ / max(er_ + es_, 1e-30), 4))
                out['moe_eff_experts'] = eff_; out['moe_load_cv'] = cv_; out['moe_dead'] = dead_
                out['moe_tok_entropy'] = ten_; out['moe_routed_share'] = rs_; out['moe_bias_changed_topk'] = bc_
                mr_ = lambda t: round(float(t.float().abs().max() / t.float().pow(2).mean().sqrt().clamp_min(1e-30)), 1)
                out['w_maxrms'] = dict(attn_wo=[mr_(b.attn.wo.weight) for b in model.blocks],
                                       shared_w2=[mr_(m_.shared.w2.weight) for m_ in moes], expert_w2=[mr_(m_.w2) for m_ in moes])
                ku_ = lambda t: round(float(((t.float() - t.float().mean()) ** 4).mean() / ((t.float() - t.float().mean()) ** 2).mean().clamp_min(1e-30) ** 2), 1)
                out['w_kurtosis'] = dict(attn_wkv=[ku_(b.attn.wkv.weight) for b in model.blocks], shared_w2=[ku_(m_.shared.w2.weight) for m_ in moes])
'''
s = s.replace(old_out, new_out)
s = s.replace('"""', '"""epic15a19 copy: + Tier-0 MoE monitors (code/patch_tier0_monitor.py).\n', 1)
open(p, 'w').write(s)
print('patched', p)
