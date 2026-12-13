"""mscale_regime: Evidence-driven SAM2.1 memory translator (Stage 2 fixed design).

Architecture grounded strictly in Stage 1 findings (experiments/findings.md, F1-F14):
- D1: Same architecture across all 6 directions, independent per-direction weights (F11, F12).
- Spatial branch (single-record, ~3.18M params):
  - S1: 1x1 linear skip connection Conv2d(64, 64, 1) (F6, F11).
  - S2: 4-scale dense 3x3 U-Net (64->32->16->8->16->32->64, ch=[64,96,144,192]) + 8x8 global pool (F5, F6, F13).
  - S3: Lightweight zero-init output-level metadata channel shift MLP(5->32->64) (F3, F6b).
- Pointer branch (decoupled from spatial UNet gradients, ~0.17M params):
  - P1: Explicit 2-regime split (conditioning vs non-conditioning) + learnable constant no_obj_ptr (F3, F4, F7).
  - P2: Calibrated 5-feature logistic soft presence gate on non-conditioning records (F3, F10).
  - P3: Low-rank linear projection (261->48->256) with train standardization buffers (F5, F7, F13).
  - P4: source_spatial 4-stat summary [mean, std, max, energy_wmean] low-rank residual (256->32->256) (F4, F9).
  - P5: Cross-record LOO pointer context [case_mean, noncond_nbr, has_other, pr_frac, pr_mean] low-rank residual (515->32->256) (F9).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_record_meta(batch: dict) -> torch.Tensor:
    """Build [N, K, 5] record metadata tensor strictly from allowed inputs."""
    pr = batch['source_presence_logit'].float()
    cond = batch['is_conditioning'].float()
    fo = torch.log1p(batch['frame_offset'].float().clamp_min(0.0))
    return torch.stack([
        cond,
        (pr > 0.0).float(),
        torch.sigmoid(pr),
        pr.clamp(-10.0, 10.0) / 10.0,
        fo / 5.0,
    ], dim=-1)


def build_gate_meta(batch: dict) -> torch.Tensor:
    """Build [N, K, 5] calibrated presence gate input strictly from allowed inputs."""
    pr = batch['source_presence_logit'].float()
    fo = torch.log1p(batch['frame_offset'].float().clamp_min(0.0))
    k_valid = batch['valid'].float().sum(dim=1, keepdim=True).expand_as(pr) / 16.0
    return torch.stack([
        pr.clamp(-30.0, 30.0) / 10.0,
        torch.sigmoid(pr),
        pr.clamp(-10.0, 10.0) / 10.0,
        fo / 5.0,
        k_valid,
    ], dim=-1)


def extract_spatial_summary(source_spatial: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Extract [N, K, 256] spatial summary [mean, std, max, energy_wmean] strictly on valid records."""
    N, K = valid.shape
    out = torch.zeros(N, K, 256, device=source_spatial.device, dtype=torch.float32)
    if not valid.any():
        return out
    sp = source_spatial[valid].float()  # [M, 64, 64, 64]
    sp_mean = sp.mean(dim=(2, 3))
    sp_std = sp.std(dim=(2, 3))
    sp_max = sp.amax(dim=(2, 3))
    sp_dev = (sp - sp_mean[:, :, None, None]).square().mean(dim=1, keepdim=True)
    w = sp_dev / (sp_dev.sum(dim=(2, 3), keepdim=True) + 1e-6)
    sp_wmean = (sp * w).sum(dim=(2, 3))
    out[valid] = torch.cat([sp_mean, sp_std, sp_max, sp_wmean], dim=-1)
    return out


def extract_pointer_cross_context(batch: dict) -> torch.Tensor:
    """Extract [N, K, 515] bug-fixed LOO cross-record pointer context with zero padding contamination.

    Features per record k:
      - pt_case_mean (256): exact leave-one-out mean of present non-conditioning pointers in case
      - nbr_pt (256): average of nearest prev/next non-conditioning pointers ordered by frame_offset
                      (conditioning records receive pt_case_mean)
      - has_other_pres (1): whether any other present non-conditioning record exists
      - pr_frac (1): exact LOO fraction of non-conditioning records with presence > 0
      - pr_mean (1): exact LOO mean of clamped presence_logit/10 over non-conditioning records
    """
    pt = batch['source_pointer'].float()          # [N, K, 256]
    pr = batch['source_presence_logit'].float()   # [N, K]
    valid = batch['valid']                        # [N, K]
    ic = batch['is_conditioning'] & valid         # [N, K]
    nc = valid & (~ic)                            # [N, K]
    fo = batch['frame_offset'].float()            # [N, K]
    N, K = valid.shape
    device = pt.device

    # 1. Exact LOO mean of present non-conditioning pointers (NaN-safe masking via torch.where)
    pres_nc = nc & (pr > 0.0)
    pres_f = pres_nc.float()                                  # [N, K]
    pt_masked = torch.where(pres_nc.unsqueeze(-1), pt, torch.zeros_like(pt))
    sum_p = pt_masked.sum(dim=1, keepdim=True)                # [N, 1, 256]
    cnt_p = pres_f.sum(dim=1, keepdim=True)                   # [N, 1]
    loo_sum = sum_p - pt_masked                               # [N, K, 256]
    loo_cnt = (cnt_p - pres_f).clamp_min(1.0).unsqueeze(-1)   # [N, K, 1]
    has_other_pres = ((cnt_p - pres_f) > 0.5).float().unsqueeze(-1)
    pt_case_mean = (loo_sum / loo_cnt) * has_other_pres

    # 2. Non-conditioning temporal neighbor average ordered by frame_offset
    nbr_pt = torch.zeros_like(pt)
    for i in range(N):
        nc_idx = torch.where(nc[i])[0]
        m = nc_idx.numel()
        if m > 1:
            ord_sub = torch.argsort(fo[i, nc_idx])
            nc_ord = nc_idx[ord_sub]
            pts_ord = pt[i, nc_ord]
            prev_p = torch.empty_like(pts_ord)
            next_p = torch.empty_like(pts_ord)
            prev_p[1:] = pts_ord[:-1]
            prev_p[0] = pts_ord[1]
            next_p[:-1] = pts_ord[1:]
            next_p[-1] = pts_ord[-2]
            nbr_pt[i, nc_ord] = 0.5 * (prev_p + next_p)
        elif m == 1:
            nbr_pt[i, nc_idx[0]] = pt_case_mean[i, nc_idx[0]]
        c_idx = torch.where(ic[i])[0]
        if c_idx.numel() > 0:
            nbr_pt[i, c_idx] = pt_case_mean[i, c_idx]

    # 3. Exact LOO presence stats over non-conditioning records (NaN-safe masking)
    nc_f = nc.float()
    nc_cnt = nc_f.sum(dim=1, keepdim=True)                    # [N, 1]
    loo_nc_cnt = (nc_cnt - nc_f).clamp_min(1.0)               # [N, K]
    pres_bin = pres_f
    pr_safe = torch.where(nc, pr.clamp(-10.0, 10.0) / 10.0, torch.zeros_like(pr))
    pr_frac = ((pres_bin.sum(dim=1, keepdim=True) - pres_bin) / loo_nc_cnt).unsqueeze(-1)
    pr_mean = ((pr_safe.sum(dim=1, keepdim=True) - pr_safe) / loo_nc_cnt).unsqueeze(-1)

    ctx = torch.cat([pt_case_mean, nbr_pt, has_other_pres, pr_frac, pr_mean], dim=-1)
    return torch.where(valid.unsqueeze(-1), ctx, torch.zeros_like(ctx))


class ResBlock3x3(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.n1 = nn.GroupNorm(8, ch)
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.n2 = nn.GroupNorm(8, ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.gelu(self.n1(x)))
        h = self.c2(F.gelu(self.n2(h)))
        return x + h


class SpatialUNet(nn.Module):
    """S1 (1x1 linear skip) + S2 (4-scale dense 3x3 U-Net + 8x8 global pool) + S3 (output meta shift)."""

    def __init__(
        self,
        channels: tuple[int, int, int, int] = (64, 96, 144, 192),
        use_skip: bool = True,
        use_unet: bool = True,
        use_global_pool: bool = True,
        use_meta_bias: bool = True,
    ):
        super().__init__()
        self.use_skip = use_skip
        self.use_unet = use_unet
        self.use_global_pool = use_global_pool
        self.use_meta_bias = use_meta_bias

        if use_skip:
            self.skip = nn.Conv2d(64, 64, 1)

        if use_unet:
            c1, c2, c3, c4 = channels
            self.enc1 = nn.Conv2d(64, c1, 3, padding=1)
            self.b1 = ResBlock3x3(c1)
            self.d1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
            self.b2 = ResBlock3x3(c2)
            self.d2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
            self.b3 = ResBlock3x3(c3)
            self.d3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1)
            self.b4 = ResBlock3x3(c4)
            if use_global_pool:
                self.glob = nn.Sequential(nn.LayerNorm(c4), nn.Linear(c4, c4), nn.GELU(), nn.Linear(c4, c4))
                nn.init.zeros_(self.glob[-1].weight)
                nn.init.zeros_(self.glob[-1].bias)
            self.u3 = nn.Conv2d(c4 + c3, c3, 3, padding=1)
            self.ub3 = ResBlock3x3(c3)
            self.u2 = nn.Conv2d(c3 + c2, c2, 3, padding=1)
            self.ub2 = ResBlock3x3(c2)
            self.u1 = nn.Conv2d(c2 + c1, c1, 3, padding=1)
            self.ub1 = ResBlock3x3(c1)
            self.out_conv = nn.Conv2d(c1, 64, 1)
            nn.init.zeros_(self.out_conv.weight)
            nn.init.zeros_(self.out_conv.bias)
        else:
            # Ablation A2: single-scale 3-block 3x3 ResNet (C0_S6)
            ch = 96
            self.in_conv = nn.Conv2d(64, ch, 3, padding=1)
            self.s6_blocks = nn.ModuleList([ResBlock3x3(ch) for _ in range(3)])
            self.out_conv = nn.Conv2d(ch, 64, 1)
            nn.init.zeros_(self.out_conv.weight)
            nn.init.zeros_(self.out_conv.bias)

        if use_meta_bias:
            self.meta_bias = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 64))
            nn.init.zeros_(self.meta_bias[-1].weight)
            nn.init.zeros_(self.meta_bias[-1].bias)

    def forward(self, x: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        if self.use_unet:
            e1 = self.b1(self.enc1(x))
            e2 = self.b2(self.d1(e1))
            e3 = self.b3(self.d2(e2))
            e4 = self.b4(self.d3(e3))
            if self.use_global_pool:
                g = self.glob(e4.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
                h = e4 + g
            else:
                h = e4
            h = self.ub3(self.u3(torch.cat([F.interpolate(h, scale_factor=2, mode='bilinear', align_corners=False), e3], dim=1)))
            h = self.ub2(self.u2(torch.cat([F.interpolate(h, scale_factor=2, mode='bilinear', align_corners=False), e2], dim=1)))
            h = self.ub1(self.u1(torch.cat([F.interpolate(h, scale_factor=2, mode='bilinear', align_corners=False), e1], dim=1)))
            y = self.out_conv(F.gelu(h))
        else:
            h = self.in_conv(x)
            for blk in self.s6_blocks:
                h = blk(h)
            y = self.out_conv(F.gelu(h))

        if self.use_skip:
            y = self.skip(x) + y
        if self.use_meta_bias:
            y = y + self.meta_bias(meta).unsqueeze(-1).unsqueeze(-1)
        return y


class LowRankLinear(nn.Module):
    """Low-rank linear map in_dim -> rank -> out_dim (or full-rank if rank <= 0)."""

    def __init__(self, in_dim: int, out_dim: int, rank: int, zero_init: bool = False):
        super().__init__()
        self.rank = rank
        if rank > 0:
            self.down = nn.Linear(in_dim, rank, bias=False)
            self.up = nn.Linear(rank, out_dim, bias=False)
            if zero_init:
                nn.init.zeros_(self.up.weight)
        else:
            self.proj = nn.Linear(in_dim, out_dim, bias=False)
            if zero_init:
                nn.init.zeros_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rank > 0:
            return self.up(self.down(x))
        return self.proj(x)


class RegimeCrossPointer(nn.Module):
    """P1 (2-regime + no_obj_ptr) + P2 (soft gate) + P3 (low-rank + std) + P4 (spatial summary) + P5 (cross-record)."""

    def __init__(
        self,
        r_pt: int = 48,
        r_aux: int = 32,
        use_soft_gate: bool = True,
        use_std: bool = True,
        use_sp_resid: bool = True,
        use_cross_resid: bool = True,
        use_regime_split: bool = True,
    ):
        super().__init__()
        self.use_soft_gate = use_soft_gate
        self.use_std = use_std
        self.use_sp_resid = use_sp_resid
        self.use_cross_resid = use_cross_resid
        self.use_regime_split = use_regime_split

        # Train-computed standardization buffers (stored in state_dict for standalone inference)
        self.register_buffer('pt_mu', torch.zeros(261))
        self.register_buffer('pt_sd', torch.ones(261))
        self.register_buffer('sp_mu', torch.zeros(256))
        self.register_buffer('sp_sd', torch.ones(256))
        self.register_buffer('cr_mu', torch.zeros(515))
        self.register_buffer('cr_sd', torch.ones(515))

        # Non-conditioning present head (also used as sole head if use_regime_split=False)
        self.b_pres = nn.Parameter(torch.zeros(256))
        self.pt_pres = LowRankLinear(261, 256, r_pt, zero_init=False)
        if use_sp_resid:
            self.sp_pres = LowRankLinear(256, 256, r_aux, zero_init=True)
        if use_cross_resid:
            self.cr_pres = LowRankLinear(515, 256, r_aux, zero_init=True)

        if use_regime_split:
            self.no_obj_ptr = nn.Parameter(torch.zeros(256))
            self.b_cond = nn.Parameter(torch.zeros(256))
            self.pt_cond = LowRankLinear(261, 256, r_pt, zero_init=False)
            if use_sp_resid:
                self.sp_cond = LowRankLinear(256, 256, r_aux, zero_init=True)
            if use_cross_resid:
                self.cr_cond = LowRankLinear(515, 256, r_aux, zero_init=True)

            if use_soft_gate:
                self.gate = nn.Linear(5, 1)
                # Initialize gate so output starts near sigmoid(source_presence_logit)
                with torch.no_grad():
                    self.gate.weight.zero_()
                    self.gate.weight[0, 0] = 10.0  # pr / 10 * 10 = pr
                    self.gate.bias.zero_()

    def set_stats(self, pt_mu, pt_sd, sp_mu, sp_sd, cr_mu, cr_sd, b_cond=None, b_pres=None, no_obj_ptr=None):
        self.pt_mu.copy_(pt_mu)
        self.pt_sd.copy_(pt_sd.clamp_min(1e-5))
        self.sp_mu.copy_(sp_mu)
        self.sp_sd.copy_(sp_sd.clamp_min(1e-5))
        self.cr_mu.copy_(cr_mu)
        self.cr_sd.copy_(cr_sd.clamp_min(1e-5))
        with torch.no_grad():
            if b_pres is not None:
                self.b_pres.copy_(b_pres)
            if self.use_regime_split:
                if b_cond is not None:
                    self.b_cond.copy_(b_cond)
                if no_obj_ptr is not None:
                    self.no_obj_ptr.copy_(no_obj_ptr)

    def forward(self, batch: dict, meta: torch.Tensor) -> torch.Tensor:
        # Always run pointer branch in float32, strictly on valid records (exact 0.0 padding invariance)
        with torch.amp.autocast('cuda', enabled=False):
            valid = batch['valid']
            N, K = valid.shape
            out = torch.zeros(N, K, 256, device=valid.device, dtype=torch.float32)
            if not valid.any():
                return out

            pt_in_v = torch.cat([batch['source_pointer'][valid].float(), meta[valid].float()], dim=-1)
            x_pt = (pt_in_v - self.pt_mu) / self.pt_sd if self.use_std else pt_in_v

            if self.use_sp_resid:
                sp_raw_v = extract_spatial_summary(batch['source_spatial'], valid)[valid]
                x_sp = (sp_raw_v - self.sp_mu) / self.sp_sd if self.use_std else sp_raw_v
            else:
                x_sp = None

            if self.use_cross_resid:
                cr_raw_v = extract_pointer_cross_context(batch)[valid]
                x_cr = (cr_raw_v - self.cr_mu) / self.cr_sd if self.use_std else cr_raw_v
            else:
                x_cr = None

            y_pres = self.b_pres + self.pt_pres(x_pt)
            if self.use_sp_resid:
                y_pres = y_pres + self.sp_pres(x_sp)
            if self.use_cross_resid:
                y_pres = y_pres + self.cr_pres(x_cr)

            if not self.use_regime_split:
                out[valid] = y_pres
                return out

            y_cond = self.b_cond + self.pt_cond(x_pt)
            if self.use_sp_resid:
                y_cond = y_cond + self.sp_cond(x_sp)
            if self.use_cross_resid:
                y_cond = y_cond + self.cr_cond(x_cr)

            if self.use_soft_gate:
                g_meta_v = build_gate_meta(batch)[valid]
                p_hat = torch.sigmoid(self.gate(g_meta_v))  # [M, 1]
            else:
                p_hat = (batch['source_presence_logit'][valid].float() > 0.0).float().unsqueeze(-1)

            y_nc = p_hat * y_pres + (1.0 - p_hat) * self.no_obj_ptr
            is_cond_v = batch['is_conditioning'][valid].unsqueeze(-1)
            out[valid] = torch.where(is_cond_v, y_cond, y_nc)
            return out


class MScaleRegimeTranslator(nn.Module):
    def __init__(
        self,
        direction: tuple[str, str],
        channels: tuple[int, int, int, int] = (64, 96, 144, 192),
        use_skip: bool = True,
        use_unet: bool = True,
        use_global_pool: bool = True,
        use_meta_bias: bool = True,
        r_pt: int = 48,
        r_aux: int = 32,
        use_soft_gate: bool = True,
        use_std: bool = True,
        use_sp_resid: bool = True,
        use_cross_resid: bool = True,
        use_regime_split: bool = True,
    ):
        super().__init__()
        self.direction = direction
        self.spatial_net = SpatialUNet(
            channels=channels,
            use_skip=use_skip,
            use_unet=use_unet,
            use_global_pool=use_global_pool,
            use_meta_bias=use_meta_bias,
        )
        self.pointer_net = RegimeCrossPointer(
            r_pt=r_pt,
            r_aux=r_aux,
            use_soft_gate=use_soft_gate,
            use_std=use_std,
            use_sp_resid=use_sp_resid,
            use_cross_resid=use_cross_resid,
            use_regime_split=use_regime_split,
        )

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        valid = batch['valid']
        meta = build_record_meta(batch)

        # Spatial branch: process valid records only (zero padding compute/contamination)
        sp_in = batch['source_spatial']
        sp_out = torch.zeros_like(sp_in, dtype=torch.float32)
        if valid.any():
            sp_out[valid] = self.spatial_net(sp_in[valid], meta[valid]).float()

        # Pointer branch
        pt_out = self.pointer_net(batch, meta)
        return sp_out, pt_out


def build(direction: tuple[str, str], **kwargs) -> MScaleRegimeTranslator:
    return MScaleRegimeTranslator(direction, **kwargs)


# Clean ablation factory entrypoints (usable directly with sandbox.evaluate --factory)
def build_no_skip(direction): return build(direction, use_skip=False)
def build_s6_single_scale(direction): return build(direction, use_unet=False)
def build_no_global_pool(direction): return build(direction, use_global_pool=False)
def build_no_meta_bias(direction): return build(direction, use_meta_bias=False)
def build_hard_gate(direction): return build(direction, use_soft_gate=False)
def build_full_rank_pt(direction): return build(direction, r_pt=0)
def build_no_std(direction): return build(direction, use_std=False)
def build_no_sp_resid(direction): return build(direction, use_sp_resid=False)
def build_no_cross_resid(direction): return build(direction, use_cross_resid=False)
def build_no_regime_split(direction): return build(direction, use_regime_split=False)
