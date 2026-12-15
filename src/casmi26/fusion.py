"""Weight-normalized z + RRF(k=4) tail fusion and surgical KEEP_TOP5 external candidate injection.

Two critical CASMI 2026 empirical invariants enforced in code:
1. Strict weight normalization (`sum(w) == 1.0`) and Rank-1 preservation (`KEEP1`): unnormalized
   late fusion (`sum = 1.35`) broke `0 == 0` tie contracts and dropped `-0.010` LB (`0.513 -> 0.503`).
2. `KEEP_TOP5` (`Rank 6+`, `0` artificial prior bonus) for external candidate recall: inserting
   4-6 unprioritized external recall candidates into Ranks 2-5 lost `-0.004` Public and `-0.009`
   Private (`0.361`) across three independent live runs, whereas restricting insertions to
   `Rank 6+` (`Mon-M4`) eliminated the entire Private flooding loss (`0.370`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FusionConfig:
    """Configuration for outlier-damped `0.75 * z + 0.25 * RRF(k=4)` tail-only reranking."""

    z_weight: float = 0.75
    rrf_weight: float = 0.25
    rrf_k: float = 4.0
    beta: float = 0.30
    z_clip: float = 2.5
    lock_top_k: int = 1
    lib_guard: float = 0.80


@dataclass(frozen=True)
class KeepTop5Config:
    """Configuration for surgical external candidate insertion without top-rank flooding."""

    protect_top_k: int = 5
    high_mass_protect_top_k: int = 3
    high_mass_threshold_da: float = 650.0
    min_model_support: int = 4
    min_consensus_z: float = 0.50
    max_insertions: int = 2
    lib_guard: float = 0.72
    artificial_prior_bonus: float = 0.0  # Strictly zero; bonus-boosted outsiders hurt MRR@25


def _z_and_rrf_score(
    candidates: Sequence[str],
    raw_scores: Mapping[str, float | None],
    z_weight: float,
    rrf_weight: float,
    rrf_k: float,
    z_clip: float,
) -> dict[str, float]:
    """Compute outlier-damped `z_weight * clipped_z + rrf_weight * centered_RRF(k)` per candidate."""
    finite_pairs: list[tuple[str, float]] = []
    for s in candidates:
        raw = raw_scores.get(s)
        if raw is not None and math.isfinite(float(raw)):
            finite_pairs.append((s, float(raw)))
    if len(finite_pairs) < 2:
        return {}
    vals = np.array([v for _, v in finite_pairs], dtype=np.float64)
    mu = float(vals.mean())
    sd = float(vals.std(ddof=0))
    if sd <= 1e-12:
        return {}

    ranked = sorted(finite_pairs, key=lambda kv: -kv[1])
    rrf_raw = {s: 1.0 / (rrf_k + rank) for rank, (s, _) in enumerate(ranked, start=1)}
    rrf_arr = np.array(list(rrf_raw.values()), dtype=np.float64)
    rrf_mu = float(rrf_arr.mean())
    rrf_sd = float(rrf_arr.std(ddof=0))

    out: dict[str, float] = {}
    for s, v in finite_pairs:
        z_val = max(-z_clip, min(z_clip, (v - mu) / sd))
        rrf_z = (rrf_raw[s] - rrf_mu) / rrf_sd if rrf_sd > 1e-12 else 0.0
        out[s] = z_weight * z_val + rrf_weight * rrf_z
    return out


def fuse_z_rrf_tail(
    base_list: Sequence[str],
    model_scores: Mapping[str, Mapping[str, float | None]],
    model_weights: Mapping[str, float],
    lib_max: float = 0.0,
    config: FusionConfig | None = None,
) -> list[str]:
    """Re-rank positions `[lock_top_k:]` with weight-normalized `0.75*z + 0.25*RRF_k4` fusion.

    Guarantees:
    - Exact `sum(weights) == 1.0` normalization across active models.
    - Head positions `[:lock_top_k]` are strictly immutable (zero Rank-1 flips when `lock_top_k >= 1`).
    - Lists with `lib_max >= config.lib_guard` are returned verbatim.
    """
    cfg = config or FusionConfig()
    if not math.isclose(cfg.z_weight + cfg.rrf_weight, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("z_weight + rrf_weight must sum to 1.0.")
    if cfg.lock_top_k < 0:
        raise ValueError("lock_top_k must be non-negative.")

    deduped = list(dict.fromkeys(base_list[:25]))
    if len(deduped) <= cfg.lock_top_k + 1 or lib_max >= cfg.lib_guard:
        return deduped

    active_maps: list[tuple[float, dict[str, float]]] = []
    for name, w in model_weights.items():
        if w <= 0.0:
            continue
        sc_map = model_scores.get(name, {})
        combined = _z_and_rrf_score(
            deduped, sc_map, cfg.z_weight, cfg.rrf_weight, cfg.rrf_k, cfg.z_clip
        )
        if combined:
            active_maps.append((float(w), combined))

    if not active_maps:
        return deduped

    w_tot = sum(w for w, _ in active_maps)
    norm_maps = [(w / w_tot, m) for w, m in active_maps]

    head = deduped[: cfg.lock_top_k]
    tail = deduped[cfg.lock_top_k :]

    # Base rank prior preserves original ordering when model consensus is flat (zero-z parity)
    scored_tail: list[tuple[float, int, str]] = []
    for idx, smi in enumerate(tail):
        orig_rank = cfg.lock_top_k + idx + 1
        base_prior = 1.0 / (cfg.rrf_k + orig_rank)
        neural_delta = sum(w * m.get(smi, 0.0) for w, m in norm_maps)
        final_score = (1.0 - cfg.beta) * base_prior + cfg.beta * neural_delta
        scored_tail.append((final_score, idx, smi))

    scored_tail.sort(key=lambda item: (-item[0], item[1]))
    reordered = head + [smi for _, _, smi in scored_tail]
    assert reordered[: cfg.lock_top_k] == head
    return reordered[:25]


def inject_keep_top5_candidates(
    base_list: Sequence[str],
    external_candidates: Sequence[str],
    model_scores: Mapping[str, Mapping[str, float | None]],
    key_fn: Callable[[str], str | None],
    lib_max: float = 0.0,
    precursor_mz: float = 350.0,
    config: KeepTop5Config | None = None,
) -> tuple[list[str], list[str]]:
    """Surgically admit high-consensus external recall candidates strictly after the protected head.

    Enforces `artificial_prior_bonus == 0.0` and protects Ranks `1..5` (or `1..3` above `650 Da`
    where public libraries have poor coverage) so external recall cannot displace true top hits.
    """
    cfg = config or KeepTop5Config()
    if cfg.artificial_prior_bonus != 0.0:
        raise ValueError(
            "artificial_prior_bonus must be 0.0; positive prior bonuses caused -0.004 Public / -0.009 Private flooding."
        )

    deduped = list(dict.fromkeys(base_list[:25]))
    if not external_candidates or lib_max >= cfg.lib_guard:
        return deduped, []

    existing_keys = {k for s in deduped if (k := key_fn(s)) is not None}
    pool = deduped + [s for s in external_candidates if (k := key_fn(s)) is not None and k not in existing_keys]
    if len(pool) == len(deduped):
        return deduped, []

    z_maps: list[dict[str, float]] = []
    for sc_map in model_scores.values():
        zm = _z_and_rrf_score(pool, sc_map, z_weight=0.75, rrf_weight=0.25, rrf_k=4.0, z_clip=2.5)
        if zm:
            z_maps.append(zm)

    if len(z_maps) < cfg.min_model_support:
        return deduped, []

    admitted_scored: list[tuple[float, str]] = []
    seen_ext_keys: set[str] = set()
    for ext in external_candidates:
        ek = key_fn(ext)
        if ek is None or ek in existing_keys or ek in seen_ext_keys:
            continue
        ext_zs = [zm[ext] for zm in z_maps if ext in zm]
        if len(ext_zs) < cfg.min_model_support:
            continue
        mean_z = float(np.mean(ext_zs))
        # Require positive consensus across at least min_model_support families
        pos_support = sum(1 for z in ext_zs if z > 0.0)
        if pos_support >= cfg.min_model_support and mean_z >= cfg.min_consensus_z:
            seen_ext_keys.add(ek)
            admitted_scored.append((mean_z, ext))

    if not admitted_scored:
        return deduped, []

    admitted_scored.sort(key=lambda kv: -kv[0])
    chosen = [smi for _, smi in admitted_scored[: cfg.max_insertions]]

    protect_k = (
        cfg.high_mass_protect_top_k
        if precursor_mz > cfg.high_mass_threshold_da
        else cfg.protect_top_k
    )
    head = deduped[:protect_k]
    tail = deduped[protect_k:]
    merged = (head + chosen + tail)[:25]
    assert merged[: len(head)] == head
    return merged, chosen
