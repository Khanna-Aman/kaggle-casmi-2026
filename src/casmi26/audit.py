"""Pre-training, pre-submission, and final-pick safety audits for MS/MS competitions.

Encodes four failure modes verified empirically during Enveda CASMI 2026:
1. Gate-4 mixed-precision gradient-cosine check (`check_gradient_precision_cosine`): caught silent
   `bf16` gradient collapse on PyG RGCNConv (`FIORA`: `cos = 0.529`) and Graphormer (`GLACIER`:
   `cos = 0.4112`), where locking `fp32` restored `cos = 1.0` and lifted `CV3` by `+0.015`.
2. Float64 NaN/Inf-checked weight souping (`average_state_dicts_fp64`).
3. Train/serve non-zero feature parity check (`audit_train_serve_parity`): catches silently
   hard-zeroed neural encoder features at inference (`-0.002` LB regression in `mon-s3`).
4. Kaggle `dataset_sources <= 31` check (`audit_dataset_sources`): `>= 32` mounts caused 7.5-8.5h
   silent queue stalls vs `< 20 min` at `<= 31`.
5. Anti-Twin Pick-2 audit (`audit_pick_pair`): flags selecting two near-identical Public-LB
   submissions instead of pairing a validated anchor with the strongest leak-free CV submission.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PickAuditResult:
    """Result of auditing a candidate Final-2 Kaggle submission pair."""

    passed: bool
    warnings: tuple[str, ...]
    pick1_id: int
    pick2_id: int
    rank1_agreement: float | None
    same_track: bool
    has_clean_cv_hedge: bool


def check_gradient_precision_cosine(
    grad_fp32: np.ndarray,
    grad_candidate: np.ndarray,
    min_cosine: float = 0.98,
    min_norm_ratio: float = 0.95,
    max_norm_ratio: float = 1.05,
) -> dict[str, object]:
    """Gate-4 audit comparing working-precision gradients against an exact `fp32` reference."""
    g32 = np.asarray(grad_fp32, dtype=np.float64).ravel()
    gc = np.asarray(grad_candidate, dtype=np.float64).ravel()
    if g32.shape != gc.shape or len(g32) == 0:
        raise ValueError("grad_fp32 and grad_candidate must be non-empty arrays of identical length.")

    n_nonfinite_32 = int(np.sum(~np.isfinite(g32)))
    n_nonfinite_c = int(np.sum(~np.isfinite(gc)))
    if n_nonfinite_32 > 0 or n_nonfinite_c > 0:
        return {
            "passed": False,
            "cosine": 0.0,
            "norm_ratio": 0.0,
            "nonfinite_fp32": n_nonfinite_32,
            "nonfinite_candidate": n_nonfinite_c,
        }

    n32 = float(np.linalg.norm(g32))
    nc = float(np.linalg.norm(gc))
    if n32 <= 1e-12 or nc <= 1e-12:
        return {
            "passed": False,
            "cosine": 0.0,
            "norm_ratio": 0.0,
            "nonfinite_fp32": 0,
            "nonfinite_candidate": 0,
        }

    cosine = float(np.dot(g32, gc) / (n32 * nc))
    norm_ratio = nc / n32
    passed = (cosine >= min_cosine) and (min_norm_ratio <= norm_ratio <= max_norm_ratio)
    return {
        "passed": bool(passed),
        "cosine": round(cosine, 6),
        "norm_ratio": round(norm_ratio, 6),
        "nonfinite_fp32": 0,
        "nonfinite_candidate": 0,
    }


def average_state_dicts_fp64(
    state_dicts: Sequence[Mapping[str, np.ndarray]],
    weights: Sequence[float],
) -> dict[str, np.ndarray]:
    """Compute a NaN/Inf-checked `float64` weighted average across model parameter dictionaries."""
    if not state_dicts or len(state_dicts) != len(weights):
        raise ValueError("state_dicts and weights must be non-empty sequences of equal length.")
    w_tot = float(sum(weights))
    if w_tot <= 0.0 or any(w < 0.0 for w in weights):
        raise ValueError("weights must be non-negative and sum to a positive value.")
    norm_w = [float(w) / w_tot for w in weights]

    keys = list(state_dicts[0].keys())
    for sd in state_dicts[1:]:
        if set(sd.keys()) != set(keys):
            raise ValueError("All state_dicts must share the exact same parameter keys.")

    out: dict[str, np.ndarray] = {}
    for k in keys:
        ref = np.asarray(state_dicts[0][k])
        if np.issubdtype(ref.dtype, np.floating):
            acc = np.zeros(ref.shape, dtype=np.float64)
            for sd, w in zip(state_dicts, norm_w, strict=True):
                arr = np.asarray(sd[k], dtype=np.float64)
                if arr.shape != ref.shape:
                    raise ValueError(f"Shape mismatch on parameter {k!r}: {arr.shape} vs {ref.shape}")
                acc += w * arr
            cast = acc.astype(ref.dtype)
            if not np.all(np.isfinite(cast)):
                raise ValueError(f"Non-finite values produced while souping parameter {k!r}.")
            out[k] = cast
        else:
            out[k] = ref.copy()
    return out


def audit_train_serve_parity(
    feature_names: Sequence[str],
    train_matrix: np.ndarray,
    serve_matrix: np.ndarray,
    min_nonzero_ratio: float = 0.05,
) -> dict[str, object]:
    """Detect features that were active during training but silently zeroed at serving time."""
    tr = np.asarray(train_matrix, dtype=np.float64)
    sv = np.asarray(serve_matrix, dtype=np.float64)
    if tr.ndim != 2 or sv.ndim != 2 or tr.shape[1] != sv.shape[1] or tr.shape[1] != len(feature_names):
        raise ValueError("train_matrix and serve_matrix must be 2D arrays matching len(feature_names).")

    dead_at_serve: list[str] = []
    nonfinite_at_serve: list[str] = []
    for col, name in enumerate(feature_names):
        if not np.all(np.isfinite(sv[:, col])):
            nonfinite_at_serve.append(name)
            continue
        tr_nz = float(np.mean(np.abs(tr[:, col]) > 1e-12))
        sv_nz = float(np.mean(np.abs(sv[:, col]) > 1e-12))
        if tr_nz >= min_nonzero_ratio and sv_nz < 1e-6:
            dead_at_serve.append(name)

    return {
        "passed": len(dead_at_serve) == 0 and len(nonfinite_at_serve) == 0,
        "dead_at_serve": dead_at_serve,
        "nonfinite_at_serve": nonfinite_at_serve,
        "n_features_checked": len(feature_names),
    }


def audit_dataset_sources(
    dataset_sources: Sequence[str],
    max_recommended: int = 31,
) -> dict[str, object]:
    """Check Kaggle `dataset_sources` count against the empirical `<= 31` queue-stall threshold."""
    unique_sources = list(dict.fromkeys(dataset_sources))
    n_sources = len(unique_sources)
    n_dups = len(dataset_sources) - n_sources
    return {
        "passed": n_sources <= max_recommended and n_dups == 0,
        "n_unique_sources": n_sources,
        "n_duplicates": n_dups,
        "max_recommended": max_recommended,
        "queue_stall_risk": n_sources > max_recommended,
    }


def audit_pick_pair(
    pick1: Mapping[str, object],
    pick2: Mapping[str, object],
    pick1_rank1: Mapping[str, str] | None = None,
    pick2_rank1: Mapping[str, str] | None = None,
    max_rank1_agreement: float = 0.97,
    n_public_eval: int = 124,
) -> PickAuditResult:
    """Audit a Final-2 submission pair against the Anti-Twin Pick-2 rule.

    Flags twin Public-LB picks (same track or >97% identical Rank-1 predictions) and checks
    whether at least one pick is anchored in the strongest leak-free offline CV / orthogonal track.
    """
    warnings: list[str] = []
    id1 = int(pick1["submission_id"])  # type: ignore[call-overload]
    id2 = int(pick2["submission_id"])  # type: ignore[call-overload]
    if id1 == id2:
        warnings.append("Pick 1 and Pick 2 reference the exact same submission_id.")

    t1 = str(pick1.get("track", ""))
    t2 = str(pick2.get("track", ""))
    same_track = bool(t1 and t1 == t2)
    if same_track:
        warnings.append(
            f"Twin-track warning: both picks belong to track {t1!r}. "
            "Pair the best validated anchor with an orthogonal clean-CV submission."
        )

    agreement: float | None = None
    if pick1_rank1 is not None and pick2_rank1 is not None:
        shared = sorted(set(pick1_rank1.keys()) & set(pick2_rank1.keys()))
        if shared:
            agreement = sum(1 for m in shared if pick1_rank1[m] == pick2_rank1[m]) / float(len(shared))
            if agreement >= max_rank1_agreement:
                warnings.append(
                    f"Rank-1 agreement is {agreement:.1%} (>= {max_rank1_agreement:.0%}); "
                    "picks behave like twins on the private split."
                )

    cv_tracks = {"np_clean_c2_consensus", "clean_room"}
    has_clean_cv_hedge = (t1 in cv_tracks) or (t2 in cv_tracks)
    if not has_clean_cv_hedge and n_public_eval < 200:
        warnings.append(
            f"No clean-CV/orthogonal hedge selected despite tiny public split (N≈{n_public_eval})."
        )

    return PickAuditResult(
        passed=len(warnings) == 0,
        warnings=tuple(warnings),
        pick1_id=id1,
        pick2_id=id2,
        rank1_agreement=None if agreement is None else round(agreement, 4),
        same_track=same_track,
        has_clean_cv_hedge=has_clean_cv_hedge,
    )
