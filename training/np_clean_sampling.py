"""NP-clean domain-conditioning rules and pairwise isomer-contrastive loss for forward simulators.

Fixes the synthetic-domain poisoning failure discovered on CASMI 2026 (Monday Dec 7 LB `-0.003`
regression when `enveda-180` was oversampled 2x and mapped exclusively onto the test-time `QTOF`
conditioning token):
1. Strictly excludes `enveda-180` (`e180_weight = 0.0`) from natural-product fine-tuning.
2. Maps only real natural-product QTOF/timsTOF libraries (`riken`, `msdial`, `enveda-np-examples`)
   to the `QTOF` conditioning token; other public NP libraries map to `Orbitrap`.
3. Pairs each positive spectrum with an in-fold, same-formula decoy isomer under a hybrid
   `0.5 * cosine + 0.5 * entropy` point loss plus a hinge + softplus pairwise isomer margin loss.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

REAL_NP_QTOF_LIBS: frozenset[str] = frozenset({"riken", "msdial", "enveda-np-examples"})
BANNED_SYNTHETIC_LIBS: frozenset[str] = frozenset({"enveda-180"})


@dataclass(frozen=True)
class IsomerMarginLossBreakdown:
    """Scalar loss breakdown returned by `compute_point_and_isomer_margin_loss`."""

    total: float
    point: float
    isomer_margin: float
    margin_violation_rate: float


def map_library_to_instrument_token(library_name: str) -> str:
    """Map a clean natural-product spectral library to its conditioning instrument token.

    Raises `ValueError` if a banned synthetic library (`enveda-180`) is passed.
    """
    lib = str(library_name).strip()
    if lib in BANNED_SYNTHETIC_LIBS:
        raise ValueError(
            f"Banned synthetic library {lib!r} must not enter NP-clean fine-tuning "
            "(poisoned the QTOF conditioning token by -0.003 LB)."
        )
    return "QTOF" if lib in REAL_NP_QTOF_LIBS else "Orbitrap"


def build_infold_isomer_decoy_pool(
    mol_ik14: Sequence[str],
    mol_formula: Sequence[str],
    mol_fold: Sequence[int],
    mol_is_synthetic: Sequence[bool],
    val_fold: int,
) -> dict[str, list[int]]:
    """Build a strictly leak-free same-formula isomer decoy pool for training fold `!= val_fold`."""
    val_iks = {
        str(ik)
        for ik, fld in zip(mol_ik14, mol_fold, strict=True)
        if int(fld) == val_fold or int(fld) < 0
    }
    by_formula: dict[str, list[int]] = defaultdict(list)
    seen_ik_by_formula: dict[str, set[str]] = defaultdict(set)

    for idx, (ik, fm, fld, is_synth) in enumerate(
        zip(mol_ik14, mol_formula, mol_fold, mol_is_synthetic, strict=True)
    ):
        if is_synth:
            continue
        if int(fld) < 0 or int(fld) == val_fold:
            continue
        ik_s = str(ik)
        fm_s = str(fm)
        if not fm_s or ik_s in val_iks or ik_s in seen_ik_by_formula[fm_s]:
            continue
        seen_ik_by_formula[fm_s].add(ik_s)
        by_formula[fm_s].append(idx)

    return {fm: idxs for fm, idxs in by_formula.items() if len(idxs) >= 2}


def compute_point_and_isomer_margin_loss(
    pos_cos_loss: torch.Tensor,
    pos_entropy_loss: torch.Tensor,
    decoy_entropy_loss: torch.Tensor | None = None,
    parent_indices: torch.Tensor | None = None,
    iso_weight: float = 0.25,
    iso_margin: float = 0.08,
    temperature: float = 0.10,
) -> tuple[torch.Tensor, IsomerMarginLossBreakdown]:
    """Compute hybrid `0.5*cos + 0.5*entropy` loss plus pairwise same-formula isomer margin loss."""
    point_loss = 0.5 * pos_cos_loss.mean() + 0.5 * pos_entropy_loss.mean()
    total = point_loss
    iso_val = 0.0
    viol = 0.0

    if decoy_entropy_loss is not None and parent_indices is not None and len(parent_indices) > 0:
        d_pos = pos_entropy_loss[parent_indices]
        gap = decoy_entropy_loss - d_pos  # Positive when decoy has higher error than true structure
        hinge = F.relu(iso_margin - gap)
        soft_pair = F.softplus((d_pos - decoy_entropy_loss) / temperature)
        iso_loss = hinge.mean() + 0.25 * soft_pair.mean()
        total = point_loss + iso_weight * iso_loss
        iso_val = float(iso_loss.detach().item())
        viol = float((gap < iso_margin).float().mean().item())

    return total, IsomerMarginLossBreakdown(
        total=float(total.detach().item()),
        point=float(point_loss.detach().item()),
        isomer_margin=iso_val,
        margin_violation_rate=viol,
    )


def sample_balanced_qtof_orbitrap_indices(
    is_qtof: np.ndarray,
    n_samples: int,
    qtof_frac: float = 0.35,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically sample a `qtof_frac` / `1 - qtof_frac` clean NP training subset."""
    mask = np.asarray(is_qtof, dtype=bool)
    idx_q = np.where(mask)[0]
    idx_o = np.where(~mask)[0]
    rng = np.random.default_rng(seed)
    n_q = min(len(idx_q), int(round(n_samples * qtof_frac)))
    n_o = min(len(idx_o), n_samples - n_q)
    picks = np.concatenate(
        [
            rng.choice(idx_q, size=n_q, replace=False) if n_q > 0 else np.zeros(0, dtype=np.int64),
            rng.choice(idx_o, size=n_o, replace=False) if n_o > 0 else np.zeros(0, dtype=np.int64),
        ]
    )
    rng.shuffle(picks)
    return picks
