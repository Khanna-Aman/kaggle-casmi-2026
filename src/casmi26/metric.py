"""Official Enveda CASMI 2026 evaluation metric (MRR@25), paired bootstrap, and item-count scaling.

Faithfully mirrors the competition scorer:
1. Removes stereochemistry before RDKit `TautomerEnumerator().Canonicalize(mol)`.
2. Truncates the resulting InChIKey to its 14-character connectivity layer (`InChIKey[:14]`).
3. Applies a fast heavy-atom composition pre-gate before tautomer canonicalization.
4. Scores ranked top-25 candidate lists with exact MRR@25 and Hit@{1,3,5,10,25}.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

_CHEM: Any
_TAUTOMER_ENUMERATOR: Any
try:
    from rdkit import Chem as _rdkit_chem
    from rdkit import RDLogger as _rdkit_logger
    from rdkit.Chem.MolStandardize import rdMolStandardize as _rdkit_std

    getattr(_rdkit_logger, "DisableLog", lambda _s: None)("rdApp.*")
    _CHEM = _rdkit_chem
    _TAUTOMER_ENUMERATOR = _rdkit_std.TautomerEnumerator()
    _HAS_RDKIT = True
except ImportError:  # pragma: no cover - exercised only when rdkit is absent
    _CHEM = None
    _TAUTOMER_ENUMERATOR = None
    _HAS_RDKIT = False

_IK14_CACHE: dict[str, str | None] = {}
_HEAVY_CACHE: dict[str, tuple[tuple[str, int], ...] | None] = {}


@dataclass(frozen=True)
class BootstrapResult:
    """Paired bootstrap comparison of two per-molecule reciprocal-rank arrays."""

    mean_delta: float
    se: float
    ci95_low: float
    ci95_high: float
    p_value_one_sided: float
    n_molecules: int
    n_improved: int
    n_regressed: int


@dataclass(frozen=True)
class ItemDeltaTranslation:
    """Translates an MRR@25 delta into equivalent molecule counts on a split of size `n_eval`."""

    delta_mrr: float
    n_eval: int
    rr_units: float
    rank1_to_rank2_equivalents: float
    rank1_to_miss_equivalents: float


def _require_rdkit() -> None:
    if not _HAS_RDKIT or _CHEM is None or _TAUTOMER_ENUMERATOR is None:
        raise ImportError(
            "RDKit is required for SMILES canonicalization. Install with `pip install 'casmi26[chem]'`."
        )


def canonicalize_smiles_to_ik14(smiles: str) -> str | None:
    """Canonicalize SMILES -> RemoveStereochemistry -> TautomerCanonicalize -> InChIKey[:14]."""
    _require_rdkit()
    if not isinstance(smiles, str) or not smiles:
        return None
    if smiles in _IK14_CACHE:
        return _IK14_CACHE[smiles]
    try:
        mol = _CHEM.MolFromSmiles(smiles)
        if mol is None:
            _IK14_CACHE[smiles] = None
            return None
        _CHEM.RemoveStereochemistry(mol)
        canon_mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
        ik14 = str(_CHEM.MolToInchiKey(canon_mol))[:14]
        _IK14_CACHE[smiles] = ik14
        return ik14
    except (ValueError, RuntimeError, TypeError):
        _IK14_CACHE[smiles] = None
        return None


def heavy_atom_composition(smiles: str) -> tuple[tuple[str, int], ...] | None:
    """Return sorted heavy-atom element counts (excluding H) for fast equivalence pre-gating."""
    _require_rdkit()
    if not isinstance(smiles, str) or not smiles:
        return None
    if smiles in _HEAVY_CACHE:
        return _HEAVY_CACHE[smiles]
    mol = _CHEM.MolFromSmiles(smiles)
    if mol is None:
        _HEAVY_CACHE[smiles] = None
        return None
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    result = tuple(sorted(counts.items()))
    _HEAVY_CACHE[smiles] = result
    return result


def compute_per_molecule_rr(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    max_rank: int = 25,
    key_fn: Callable[[str], str | None] | None = None,
    pregate_fn: Callable[[str], object | None] | None = None,
) -> pd.DataFrame:
    """Compute per-molecule reciprocal rank and Hit@k metrics matching the official CASMI scorer.

    Optional `key_fn` and `pregate_fn` allow deterministic unit testing without RDKit while
    defaulting to the exact RDKit stereo-stripped tautomer `InChIKey[:14]` implementation.
    """
    required = ["molecule_id", "smiles"]
    if not all(col in submission.columns for col in required):
        raise ValueError(f"Submission missing required columns: {required}")
    if not all(col in solution.columns for col in required):
        raise ValueError(f"Solution missing required columns: {required}")
    if submission["molecule_id"].duplicated().any():
        raise ValueError("Each molecule_id must appear exactly once in submission.")
    if bool(submission[required].isna().any().any()):
        raise ValueError("Submission contains NaN in required columns.")

    resolve_key = key_fn if key_fn is not None else canonicalize_smiles_to_ik14
    resolve_pregate = pregate_fn if pregate_fn is not None else (
        heavy_atom_composition if key_fn is None else None
    )

    guesses_by_mid: dict[str, list[str]] = {}
    for mid, raw_guesses in zip(submission["molecule_id"], submission["smiles"], strict=True):
        parsed = [c.strip() for c in str(raw_guesses).split(";") if c.strip()]
        if not parsed:
            raise ValueError(f"No guesses provided for molecule_id {mid!r}.")
        if len(parsed) > max_rank:
            raise ValueError(
                f"At most {max_rank} guesses allowed per molecule_id; got {len(parsed)} for {mid!r}."
            )
        guesses_by_mid[str(mid)] = parsed

    records: list[dict[str, object]] = []
    for _, row in solution.iterrows():
        mid = str(row["molecule_id"])
        accept_raw = str(row["smiles"])
        accept_list = [s.strip() for s in accept_raw.split(",") if s.strip()]
        accept_keys = {k for k in (resolve_key(s) for s in accept_list) if k}
        if not accept_keys:
            raise ValueError(f"Unparseable solution SMILES for {mid!r}: {accept_raw!r}")

        accept_pregates: set[object] | None = None
        if resolve_pregate is not None:
            accept_pregates = {g for g in (resolve_pregate(s) for s in accept_list) if g is not None}

        rr = 0.0
        hit_rank = 0
        for rank, guess in enumerate(guesses_by_mid.get(mid, []), start=1):
            if accept_pregates is not None and resolve_pregate is not None:
                if resolve_pregate(guess) not in accept_pregates:
                    continue
            if resolve_key(guess) in accept_keys:
                rr = 1.0 / rank
                hit_rank = rank
                break

        rec: dict[str, object] = {
            "molecule_id": mid,
            "rr": rr,
            "hit_rank": hit_rank,
            "hit_at_1": int(hit_rank == 1),
            "hit_at_3": int(1 <= hit_rank <= 3),
            "hit_at_5": int(1 <= hit_rank <= 5),
            "hit_at_10": int(1 <= hit_rank <= 10),
            "hit_at_25": int(1 <= hit_rank <= 25),
        }
        if "tier" in solution.columns:
            rec["tier"] = row["tier"]
        records.append(rec)

    return pd.DataFrame(records)


def score_mrr25(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    max_rank: int = 25,
    key_fn: Callable[[str], str | None] | None = None,
) -> float:
    """Return exact scalar MRR@25."""
    per_mol = compute_per_molecule_rr(solution, submission, max_rank=max_rank, key_fn=key_fn)
    return float(per_mol["rr"].mean())


def paired_bootstrap_delta(
    rr_new: np.ndarray | list[float],
    rr_base: np.ndarray | list[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> BootstrapResult:
    """Run a deterministic paired bootstrap test of `rr_new - rr_base`."""
    a = np.asarray(rr_new, dtype=np.float64)
    b = np.asarray(rr_base, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("rr_new and rr_base must be non-empty 1D arrays of identical length.")
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    return BootstrapResult(
        mean_delta=float(diff.mean()),
        se=float(boot_means.std(ddof=1)),
        ci95_low=float(np.percentile(boot_means, 2.5)),
        ci95_high=float(np.percentile(boot_means, 97.5)),
        p_value_one_sided=float(np.mean(boot_means <= 0.0)),
        n_molecules=n,
        n_improved=int(np.sum(diff > 1e-12)),
        n_regressed=int(np.sum(diff < -1e-12)),
    )


def translate_delta_to_items(delta_mrr: float, n_eval: int = 124) -> ItemDeltaTranslation:
    """Convert an MRR@25 delta into equivalent molecule flips on a test split of size `n_eval`.

    On CASMI's public split (`31%` of ~400 molecules, `n_eval ≈ 124`), a single Rank-1 hit
    slipping to Rank 2 costs `-0.5 / 124 ≈ -0.0040`, and slipping to Rank >= 4 costs `-0.006..-0.008`.
    """
    if n_eval <= 0:
        raise ValueError("n_eval must be positive.")
    rr_units = float(delta_mrr) * n_eval
    return ItemDeltaTranslation(
        delta_mrr=float(delta_mrr),
        n_eval=n_eval,
        rr_units=rr_units,
        rank1_to_rank2_equivalents=rr_units / 0.5,
        rank1_to_miss_equivalents=rr_units,
    )
