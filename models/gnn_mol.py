"""Pure-PyTorch 2D Molecular Graph (GINEConv / MPNN) encoder and dual-encoder model.

Zero external graph-library dependencies (uses only PyTorch + RDKit). Designed to resolve
Morgan-fingerprint bit-collision and regioisomer blind spots shared by fingerprint-only towers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem

from models.spec_transformer import SpectrumTower

ATOM_NUMS = (6, 7, 8, 16, 15, 9, 17, 35, 53, 14, 5, 11, 19, 12, 20)
NODE_FEAT_DIM = 38
EDGE_FEAT_DIM = 14


def smiles_to_graph(smiles: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert SMILES to `(node_x [V, 38], edge_src [E], edge_dst [E], edge_attr [E, 14])`."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        nx = np.zeros((1, NODE_FEAT_DIM), dtype=np.uint8)
        nx[0, 0] = 1
        return (
            nx,
            np.zeros(0, dtype=np.uint16),
            np.zeros(0, dtype=np.uint16),
            np.zeros((0, EDGE_FEAT_DIM), dtype=np.uint8),
        )

    n_atoms = mol.GetNumAtoms()
    nx = np.zeros((n_atoms, NODE_FEAT_DIM), dtype=np.uint8)
    hyb_map = {
        Chem.HybridizationType.SP: 0,
        Chem.HybridizationType.SP2: 1,
        Chem.HybridizationType.SP3: 2,
        Chem.HybridizationType.SP3D: 3,
        Chem.HybridizationType.SP3D2: 4,
    }
    ring_info = mol.GetRingInfo()
    for idx, atom in enumerate(mol.GetAtoms()):
        anum = atom.GetAtomicNum()
        a_slot = ATOM_NUMS.index(anum) if anum in ATOM_NUMS else len(ATOM_NUMS)
        nx[idx, a_slot] = 1
        nx[idx, 16 + min(5, atom.GetTotalDegree())] = 1
        nx[idx, 22 + max(-2, min(2, atom.GetFormalCharge())) + 2] = 1
        nx[idx, 27 + min(4, atom.GetTotalNumHs())] = 1

        hyb = hyb_map.get(atom.GetHybridization(), 5)
        nx[idx, 32] = int(hyb == 0)
        nx[idx, 33] = int(hyb == 1)
        nx[idx, 34] = int(hyb == 2)
        nx[idx, 35] = int(atom.GetIsAromatic())
        nx[idx, 36] = int(atom.IsInRing())
        nx[idx, 37] = int(ring_info.NumAtomRings(idx) >= 2 or atom.IsInRingSize(5) or atom.IsInRingSize(6))

    src_list: list[int] = []
    dst_list: list[int] = []
    eattr_list: list[np.ndarray] = []
    bt_map = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3,
    }
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        ef = np.zeros(EDGE_FEAT_DIM, dtype=np.uint8)
        ef[bt_map.get(bond.GetBondType(), 4)] = 1
        ef[5] = int(bond.GetIsConjugated())
        ef[6] = int(bond.IsInRing())
        ef[7 + min(3, int(bond.GetStereo()))] = 1
        ef[11] = int(bond.IsInRingSize(5))
        ef[12] = int(bond.IsInRingSize(6))
        ef[13] = int(bond.IsInRing() and not bond.IsInRingSize(5) and not bond.IsInRingSize(6))
        src_list.extend([u, v])
        dst_list.extend([v, u])
        eattr_list.extend([ef, ef])

    if not src_list:
        return (
            nx,
            np.zeros(0, dtype=np.uint16),
            np.zeros(0, dtype=np.uint16),
            np.zeros((0, EDGE_FEAT_DIM), dtype=np.uint8),
        )
    return (
        nx,
        np.asarray(src_list, dtype=np.uint16),
        np.asarray(dst_list, dtype=np.uint16),
        np.stack(eattr_list, axis=0),
    )


def collate_graphs(
    graphs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Collate molecular graphs into disjoint batched PyTorch tensors."""
    n_graphs = len(graphs)
    if n_graphs == 0:
        return (
            torch.zeros((0, NODE_FEAT_DIM), dtype=torch.float32),
            torch.zeros((2, 0), dtype=torch.long),
            torch.zeros((0, EDGE_FEAT_DIM), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.long),
            0,
        )
    tot_v = sum(g[0].shape[0] for g in graphs)
    tot_e = sum(g[1].shape[0] for g in graphs)
    xs = np.empty((tot_v, NODE_FEAT_DIM), dtype=np.float32)
    bidx = np.empty(tot_v, dtype=np.int64)
    esrc = np.empty(tot_e, dtype=np.int64)
    edst = np.empty(tot_e, dtype=np.int64)
    eattr = np.empty((tot_e, EDGE_FEAT_DIM), dtype=np.float32)
    v_off, e_off = 0, 0
    for gi, (nx, s, d, ea) in enumerate(graphs):
        nv, ne = nx.shape[0], s.shape[0]
        xs[v_off : v_off + nv] = nx
        bidx[v_off : v_off + nv] = gi
        if ne > 0:
            esrc[e_off : e_off + ne] = s.astype(np.int64) + v_off
            edst[e_off : e_off + ne] = d.astype(np.int64) + v_off
            eattr[e_off : e_off + ne] = ea
            e_off += ne
        v_off += nv
    edge_index = (
        torch.from_numpy(np.stack([esrc, edst], axis=0)) if tot_e > 0 else torch.zeros((2, 0), dtype=torch.long)
    )
    return torch.from_numpy(xs), edge_index, torch.from_numpy(eattr), torch.from_numpy(bidx), n_graphs


class GINEConvLayer(nn.Module):
    """Residual pure-PyTorch GINEConv layer with LayerNorm and 2-layer FFN."""

    def __init__(self, hidden: int, edge_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.edge_proj = nn.Linear(edge_dim, hidden)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        agg = torch.zeros_like(x)
        if edge_index.shape[1] > 0:
            src, dst = edge_index[0], edge_index[1]
            msg = F.gelu(x[src] + self.edge_proj(edge_attr))
            agg.index_add_(0, dst, msg)
        return self.norm(x + self.mlp((1.0 + self.eps) * x + agg))


class MolGNNTower(nn.Module):
    """5-layer GINEConv molecule encoder with global mean + attention pooling."""

    def __init__(
        self,
        d_model: int = 256,
        hidden: int = 256,
        n_layers: int = 5,
        desc_dim: int = 16,
        elem_dim: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.hidden = hidden
        self.node_in = nn.Sequential(
            nn.Linear(NODE_FEAT_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.edge_in = nn.Linear(EDGE_FEAT_DIM, hidden)
        self.layers = nn.ModuleList([GINEConvLayer(hidden, hidden, dropout=dropout) for _ in range(n_layers)])
        self.pool_attn = nn.Linear(hidden, 1)
        self.meta_proj = nn.Sequential(
            nn.Linear(desc_dim + elem_dim, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden * 2 + hidden // 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )

    def forward(
        self,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch_idx: torch.Tensor,
        num_graphs: int,
        desc: torch.Tensor,
        elems: torch.Tensor,
    ) -> torch.Tensor:
        h = self.node_in(node_x)
        eh = (
            self.edge_in(edge_attr)
            if edge_attr.shape[0] > 0
            else torch.zeros((0, self.hidden), device=h.device, dtype=h.dtype)
        )
        for layer in self.layers:
            h = layer(h, edge_index, eh)

        mean_p = torch.zeros((num_graphs, self.hidden), device=h.device, dtype=h.dtype)
        cnt = torch.zeros((num_graphs, 1), device=h.device, dtype=h.dtype)
        mean_p.index_add_(0, batch_idx, h)
        cnt.index_add_(0, batch_idx, torch.ones((h.shape[0], 1), device=h.device, dtype=h.dtype))
        mean_p = mean_p / cnt.clamp(min=1.0)

        w = torch.exp(torch.clamp(self.pool_attn(h).squeeze(-1), -20.0, 20.0))
        w_sum = torch.zeros((num_graphs,), device=h.device, dtype=h.dtype)
        w_sum.index_add_(0, batch_idx, w)
        alpha = (w / w_sum[batch_idx].clamp(min=1e-8)).unsqueeze(-1)
        attn_p = torch.zeros((num_graphs, self.hidden), device=h.device, dtype=h.dtype)
        attn_p.index_add_(0, batch_idx, alpha * h)

        meta_h = self.meta_proj(torch.cat([desc, elems], dim=-1))
        return F.normalize(self.out_proj(torch.cat([mean_p, attn_p, meta_h], dim=-1)), p=2, dim=-1)


class GNNDualEncoderModel(nn.Module):
    """Dual-encoder pairing `SpectrumTower` with `MolGNNTower`."""

    def __init__(
        self,
        n_adducts: int = 64,
        d_model: int = 256,
        gnn_hidden: int = 256,
        n_gnn_layers: int = 5,
        n_peak_layers: int = 4,
        n_scan_layers: int = 2,
    ) -> None:
        super().__init__()
        self.spec_tower = SpectrumTower(
            n_adducts=n_adducts,
            d_model=d_model,
            n_peak_layers=n_peak_layers,
            n_scan_layers=n_scan_layers,
        )
        self.mol_tower = MolGNNTower(d_model=d_model, hidden=gnn_hidden, n_layers=n_gnn_layers)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def get_scale(self) -> torch.Tensor:
        return torch.clamp(self.logit_scale.exp(), max=50.0)
