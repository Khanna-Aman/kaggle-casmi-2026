"""Multi-resolution 0.1 Da / 1.0 Da Dilated 1D-CNN + Squeeze-and-Excitation Neutral-Loss ResNet.

Provides an orthogonal inductive bias to `SpecTransformerDualEncoder`:
- Vectorized binning of variable-scan bags into 10 spectral channels (pos/neg fragment & neutral-loss
  at 0.1 Da resolution with simultaneous max-sqrt and mean-log pooling, plus 1.0 Da coarse envelopes).
- Multi-scale dilated 1D residual blocks with Squeeze-and-Excitation channel attention.
- Strictly free of `instrument_type` and `ingest_lib` inputs.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.spec_transformer import FourierMassEncoder, MoleculeTower


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D spectral feature maps."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class DilatedResBlock1D(nn.Module):
    """Multi-scale dilated 1D residual block with Squeeze-and-Excitation."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation1: int = 1,
        dilation2: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        pad1 = (kernel_size - 1) * dilation1 // 2
        pad2 = (kernel_size - 1) * dilation2 // 2
        self.net = nn.Sequential(
            nn.GroupNorm(num_groups=min(16, channels), num_channels=channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad1, dilation=dilation1),
            nn.GroupNorm(num_groups=min(16, channels), num_channels=channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad2, dilation=dilation2),
            SEBlock1D(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class BinnedSpectrumResNet1D(nn.Module):
    """Multi-resolution 1D-CNN + Dilated Neutral-Loss ResNet over multi-scan bags."""

    def __init__(
        self,
        n_adducts: int = 64,
        n_bins: int = 5000,
        max_mz: float = 500.0,
        d_model: int = 256,
        fp_dim: int = 4264,
        n_elems: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_bins = n_bins
        self.max_mz = float(max_mz)
        self.d_model = d_model

        self.stem = nn.Sequential(
            nn.Conv1d(10, 64, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            DilatedResBlock1D(128, kernel_size=5, dilation1=1, dilation2=2, dropout=dropout),
            DilatedResBlock1D(128, kernel_size=5, dilation1=2, dilation2=4, dropout=dropout),
        )
        self.stage2 = nn.Sequential(
            nn.Conv1d(128, 192, kernel_size=5, stride=5, padding=2),
            DilatedResBlock1D(192, kernel_size=5, dilation1=1, dilation2=2, dropout=dropout),
            DilatedResBlock1D(192, kernel_size=5, dilation1=2, dilation2=4, dropout=dropout),
        )
        self.stage3 = nn.Sequential(
            nn.Conv1d(192, d_model, kernel_size=5, stride=5, padding=2),
            DilatedResBlock1D(d_model, kernel_size=5, dilation1=1, dilation2=2, dropout=dropout),
            DilatedResBlock1D(d_model, kernel_size=5, dilation1=2, dilation2=4, dropout=dropout),
            nn.GroupNorm(min(16, d_model), d_model),
            nn.GELU(),
        )
        self.spatial_attn = nn.Linear(d_model, 1)

        self.pmz_enc = FourierMassEncoder(n_freqs=24, min_period=0.01, max_period=600.0)
        self.adduct_emb = nn.Embedding(n_adducts + 2, 32)
        self.ion_emb = nn.Embedding(3, 16)
        self.ce_proj = nn.Sequential(nn.Linear(2, 16), nn.GELU())
        self.meta_proj = nn.Sequential(
            nn.Linear(48 + 32 + 16 + 16, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.fuse_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.emb_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.fp_head = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, fp_dim),
        )
        self.elem_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, n_elems),
        )

    def _bin_scan_bag(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        peak_mask: torch.Tensor,
        scan_pmz: torch.Tensor,
        scan_ion: torch.Tensor,
        scan_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, S, K = peak_mz.shape
        L = self.n_bins
        device = peak_mz.device

        valid_peak = peak_mask & scan_mask.unsqueeze(-1)
        sqrt_i = torch.where(valid_peak, torch.sqrt(torch.clamp(peak_int, min=0.0)), torch.zeros_like(peak_int))
        log_i = torch.where(
            valid_peak,
            torch.log1p(100.0 * torch.clamp(peak_int, min=0.0)) / math.log(101.0),
            torch.zeros_like(peak_int),
        )

        nl = scan_pmz.unsqueeze(-1) - peak_mz
        bins_per_da = float(L) / self.max_mz
        frag_bin = torch.clamp((peak_mz * bins_per_da).long(), 0, L - 1)
        nl_bin = torch.clamp(((nl + 10.0) * bins_per_da).long(), 0, L - 1)

        is_pos_scan = (scan_ion == 0) & scan_mask
        is_neg_scan = (scan_ion != 0) & scan_mask
        n_pos = is_pos_scan.sum(dim=1, keepdim=True).clamp(min=1).float()
        n_neg = is_neg_scan.sum(dim=1, keepdim=True).clamp(min=1).float()

        pos_mask_3d = is_pos_scan.unsqueeze(-1) & valid_peak
        neg_mask_3d = is_neg_scan.unsqueeze(-1) & valid_peak

        flat_f_bin = frag_bin.view(B, S * K)
        flat_nl_bin = nl_bin.view(B, S * K)

        pos_sqrt = torch.where(pos_mask_3d, sqrt_i, torch.zeros_like(sqrt_i)).view(B, S * K)
        pos_log = torch.where(pos_mask_3d, log_i, torch.zeros_like(log_i)).view(B, S * K)
        neg_sqrt = torch.where(neg_mask_3d, sqrt_i, torch.zeros_like(sqrt_i)).view(B, S * K)
        neg_log = torch.where(neg_mask_3d, log_i, torch.zeros_like(log_i)).view(B, S * K)

        ch = torch.zeros((B, 8, L), dtype=torch.float32, device=device)
        ch[:, 0, :].scatter_reduce_(1, flat_f_bin, pos_sqrt, reduce="amax", include_self=True)
        ch[:, 2, :].scatter_reduce_(1, flat_nl_bin, pos_sqrt, reduce="amax", include_self=True)
        ch[:, 4, :].scatter_reduce_(1, flat_f_bin, neg_sqrt, reduce="amax", include_self=True)
        ch[:, 6, :].scatter_reduce_(1, flat_nl_bin, neg_sqrt, reduce="amax", include_self=True)

        ch[:, 1, :].scatter_add_(1, flat_f_bin, pos_log)
        ch[:, 1, :] /= n_pos
        ch[:, 3, :].scatter_add_(1, flat_nl_bin, pos_log)
        ch[:, 3, :] /= n_pos
        ch[:, 5, :].scatter_add_(1, flat_f_bin, neg_log)
        ch[:, 5, :] /= n_neg
        ch[:, 7, :].scatter_add_(1, flat_nl_bin, neg_log)
        ch[:, 7, :] /= n_neg

        coarse_frag = F.avg_pool1d(ch[:, 0:1, :] + ch[:, 4:5, :], kernel_size=11, stride=1, padding=5)
        coarse_nl = F.avg_pool1d(ch[:, 2:3, :] + ch[:, 6:7, :], kernel_size=11, stride=1, padding=5)
        return torch.cat([ch, coarse_frag, coarse_nl], dim=1)

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        peak_mask: torch.Tensor,
        scan_pmz: torch.Tensor,
        scan_adduct: torch.Tensor,
        scan_ion: torch.Tensor,
        scan_ce: torch.Tensor,
        scan_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = peak_mz.shape
        N = B * S

        x_bins = self._bin_scan_bag(peak_mz, peak_int, peak_mask, scan_pmz, scan_ion, scan_mask)
        feat = self.stage3(self.stage2(self.stage1(self.stem(x_bins))))

        p_max = feat.max(dim=-1).values
        p_mean = feat.mean(dim=-1)
        attn_w = F.softmax(self.spatial_attn(feat.transpose(1, 2)), dim=1)
        p_attn = (feat.transpose(1, 2) * attn_w).sum(dim=1)

        ce_flat = scan_ce.view(N)
        ce_unk = (ce_flat < 0).float()
        ce_val = torch.where(ce_unk > 0.5, torch.zeros_like(ce_flat), torch.clamp(ce_flat, 0.0, 150.0) / 100.0)
        ce_in = torch.stack([ce_val, ce_unk], dim=-1)

        meta_in = torch.cat(
            [
                self.pmz_enc(scan_pmz.view(N)),
                self.adduct_emb(torch.clamp(scan_adduct.view(N), 0, self.adduct_emb.num_embeddings - 1)),
                self.ion_emb(torch.clamp(scan_ion.view(N), 0, 2)),
                self.ce_proj(ce_in),
            ],
            dim=-1,
        )
        meta_scan = self.meta_proj(meta_in).view(B, S, self.d_model)
        smask_f = scan_mask.unsqueeze(-1).float()
        meta_bag = (meta_scan * smask_f).sum(dim=1) / smask_f.sum(dim=1).clamp(min=1.0)

        h = self.fuse_proj(torch.cat([p_max, p_mean, p_attn, meta_bag], dim=-1))
        z_spec = F.normalize(self.emb_head(h), p=2, dim=-1)
        fp_logits = self.fp_head(h)
        elem_pred = self.elem_head(h)
        return z_spec, fp_logits, elem_pred


class SubformulaCNNDualEncoder(nn.Module):
    """Dual-encoder pairing `BinnedSpectrumResNet1D` with `MoleculeTower`."""

    def __init__(
        self,
        n_adducts: int = 64,
        d_model: int = 256,
        n_bins: int = 5000,
        max_mz: float = 500.0,
        fp_dim: int = 4264,
    ) -> None:
        super().__init__()
        self.spec_tower = BinnedSpectrumResNet1D(
            n_adducts=n_adducts,
            n_bins=n_bins,
            max_mz=max_mz,
            d_model=d_model,
            fp_dim=fp_dim,
        )
        self.mol_tower = MoleculeTower(fp_dim=fp_dim, d_model=d_model)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def get_scale(self) -> torch.Tensor:
        return torch.clamp(self.logit_scale.exp(), max=50.0)
