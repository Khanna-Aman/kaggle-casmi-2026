"""Instrument-invariant hierarchical Peak-Set + Multi-Scan Cross-Polarity Transformer dual-encoder.

Design highlights:
- Strictly free of `instrument_type` and `ingest_lib` conditioning tokens to prevent overfitting
  on synthetic `enveda-180` timsTOF spectra.
- Continuous multi-scale Fourier mass encodings (`0.005 Da` to `600 Da`) for both fragment m/z
  and neutral loss (`precursor_mz - peak_mz`).
- Hierarchical attention: Peak-Set Transformer per scan followed by Cross-Scan / Cross-Polarity
  Transformer pooling over multi-scan bags (multiple collision energies + pos/neg modes).
- Multi-task contrastive objective combining mass-window hard-negative InfoNCE, 4,264-bit
  multi-fingerprint prediction, and elemental formula count regression.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierMassEncoder(nn.Module):
    """Multi-scale sinusoidal encoding of exact m/z and neutral loss down to 0.005 Da."""

    freqs: torch.Tensor

    def __init__(self, n_freqs: int = 24, min_period: float = 0.005, max_period: float = 600.0) -> None:
        super().__init__()
        freqs = 2.0 * math.pi / np.geomspace(min_period, max_period, n_freqs, dtype=np.float32)
        self.register_buffer("freqs", torch.from_numpy(freqs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ang = x.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class SpectrumTower(nn.Module):
    """Hierarchical Peak-Attention -> Multi-Scan Cross-Polarity Transformer encoder."""

    def __init__(
        self,
        n_adducts: int = 64,
        d_model: int = 256,
        n_peak_layers: int = 4,
        n_scan_layers: int = 2,
        n_heads: int = 8,
        fp_dim: int = 4264,
        n_elems: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.mz_enc = FourierMassEncoder(n_freqs=24, min_period=0.005, max_period=600.0)
        self.nl_enc = FourierMassEncoder(n_freqs=24, min_period=0.005, max_period=600.0)
        self.pmz_enc = FourierMassEncoder(n_freqs=24, min_period=0.01, max_period=600.0)

        self.peak_proj = nn.Sequential(
            nn.Linear(48 + 48 + 5, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Scan CLS conditioning (strictly NO instrument_type or ingest_lib tokens)
        self.adduct_emb = nn.Embedding(n_adducts + 2, 32)
        self.ion_emb = nn.Embedding(3, 16)
        self.ce_proj = nn.Sequential(nn.Linear(2, 16), nn.GELU())
        self.scan_cls_proj = nn.Sequential(
            nn.Linear(48 + 32 + 16 + 16, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        peak_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.peak_encoder = nn.TransformerEncoder(
            peak_layer, num_layers=n_peak_layers, enable_nested_tensor=False
        )

        self.mol_cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        scan_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.scan_encoder = nn.TransformerEncoder(
            scan_layer, num_layers=n_scan_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(d_model)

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
        B, S, K = peak_mz.shape
        N = B * S

        mz = peak_mz.view(N, K)
        pin = peak_int.view(N, K)
        pmask = peak_mask.view(N, K)
        pmz = scan_pmz.view(N, 1)

        nl = torch.clamp(pmz - mz, min=-20.0, max=600.0)
        sqrt_i = torch.sqrt(torch.clamp(pin, min=0.0))
        log_i = torch.log1p(100.0 * torch.clamp(pin, min=0.0)) / math.log(101.0)
        is_prec = (torch.abs(mz - pmz) <= 0.02).float()

        p_feats = torch.cat(
            [
                self.mz_enc(mz),
                self.nl_enc(nl),
                (mz / 500.0).unsqueeze(-1),
                (nl / 500.0).unsqueeze(-1),
                sqrt_i.unsqueeze(-1),
                log_i.unsqueeze(-1),
                is_prec.unsqueeze(-1),
            ],
            dim=-1,
        )
        p_tok = self.peak_proj(p_feats)

        ce_flat = scan_ce.view(N)
        ce_unk = (ce_flat < 0).float()
        ce_val = torch.where(ce_unk > 0.5, torch.zeros_like(ce_flat), torch.clamp(ce_flat, 0.0, 150.0) / 100.0)
        ce_in = torch.stack([ce_val, ce_unk], dim=-1)

        cls_in = torch.cat(
            [
                self.pmz_enc(scan_pmz.view(N)),
                self.adduct_emb(torch.clamp(scan_adduct.view(N), 0, self.adduct_emb.num_embeddings - 1)),
                self.ion_emb(torch.clamp(scan_ion.view(N), 0, 2)),
                self.ce_proj(ce_in),
            ],
            dim=-1,
        )
        cls_tok = self.scan_cls_proj(cls_in).unsqueeze(1)

        seq = torch.cat([cls_tok, p_tok], dim=1)
        cls_valid = torch.ones((N, 1), dtype=torch.bool, device=pmask.device)
        pad_mask = ~torch.cat([cls_valid, pmask], dim=1)

        enc = self.peak_encoder(seq, src_key_padding_mask=pad_mask)
        scan_repr = enc[:, 0, :].view(B, S, self.d_model)

        mol_tok = self.mol_cls.expand(B, -1, -1)
        mol_seq = torch.cat([mol_tok, scan_repr], dim=1)
        mol_pad = ~torch.cat([torch.ones((B, 1), dtype=torch.bool, device=scan_mask.device), scan_mask], dim=1)
        mol_enc = self.scan_encoder(mol_seq, src_key_padding_mask=mol_pad)
        h = self.out_norm(mol_enc[:, 0, :])

        z_spec = F.normalize(self.emb_head(h), p=2, dim=-1)
        fp_logits = self.fp_head(h)
        elem_pred = self.elem_head(h)
        return z_spec, fp_logits, elem_pred


class ResidualBlock(nn.Module):
    """Pre-norm residual MLP block."""

    def __init__(self, d: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.Dropout(dropout),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class MoleculeTower(nn.Module):
    """Encodes multi-fingerprint (4264-d) + RDKit descriptors (16-d) + element counts (10-d)."""

    def __init__(
        self,
        fp_dim: int = 4264,
        desc_dim: int = 16,
        elem_dim: int = 10,
        d_model: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(fp_dim + desc_dim + elem_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, d_model),
        )
        self.blocks = nn.Sequential(
            ResidualBlock(d_model, dropout=dropout),
            ResidualBlock(d_model, dropout=dropout),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, fp: torch.Tensor, desc: torch.Tensor, elems: torch.Tensor) -> torch.Tensor:
        x = torch.cat([fp, desc, elems], dim=-1)
        h = self.out_norm(self.blocks(self.in_proj(x)))
        return F.normalize(h, p=2, dim=-1)


class SpecTransformerDualEncoder(nn.Module):
    """Dual-encoder pairing `SpectrumTower` and `MoleculeTower` with learnable temperature."""

    def __init__(
        self,
        n_adducts: int = 64,
        d_model: int = 256,
        n_peak_layers: int = 4,
        n_scan_layers: int = 2,
        fp_dim: int = 4264,
    ) -> None:
        super().__init__()
        self.spec_tower = SpectrumTower(
            n_adducts=n_adducts,
            d_model=d_model,
            n_peak_layers=n_peak_layers,
            n_scan_layers=n_scan_layers,
            fp_dim=fp_dim,
        )
        self.mol_tower = MoleculeTower(fp_dim=fp_dim, d_model=d_model)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def get_scale(self) -> torch.Tensor:
        return torch.clamp(self.logit_scale.exp(), max=50.0)
