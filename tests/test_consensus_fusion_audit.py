"""Tests for C2 k-of-n consensus gating, KEEP_TOP5 / z+RRF fusion, and safety audits."""

from __future__ import annotations

import numpy as np
import pytest

from casmi26.audit import (
    audit_dataset_sources,
    audit_pick_pair,
    audit_train_serve_parity,
    average_state_dicts_fp64,
    check_gradient_precision_cosine,
)
from casmi26.consensus import C2ConsensusConfig, run_c2_consensus_gate
from casmi26.fusion import FusionConfig, KeepTop5Config, fuse_z_rrf_tail, inject_keep_top5_candidates


def test_c2_consensus_gate_respects_k_threshold_formula_and_lib_guard() -> None:
    formulas = {"Q1": "C15H10O7", "Q2": "C15H10O7", "Q1_STEREO": "C15H10O7", "OTHER": "C10H8O4"}
    keys = {"Q1": "IK_Q1", "Q2": "IK_Q2", "Q1_STEREO": "IK_Q1", "OTHER": "IK_OTHER"}

    lists = {
        "m_swap": ["Q1", "Q2", "OTHER"],
        "m_lib_guarded": ["Q1", "Q2", "OTHER"],
        "m_same_key": ["Q1", "Q1_STEREO", "OTHER"],
    }
    lib_max = {"m_swap": 0.20, "m_lib_guarded": 0.90, "m_same_key": 0.20}

    # 3 of 4 judges prefer Q2 > Q1; 1 judge prefers Q1 > Q2
    pro_q2 = {"Q1": 0.10, "Q2": 0.95, "Q1_STEREO": 0.95, "OTHER": -0.50}
    pro_q1 = {"Q1": 0.65, "Q2": 0.50, "Q1_STEREO": 0.50, "OTHER": -0.50}
    scores = {
        "mist": {"m_swap": pro_q2, "m_lib_guarded": pro_q2, "m_same_key": pro_q2},
        "dreams": {"m_swap": pro_q2, "m_lib_guarded": pro_q2, "m_same_key": pro_q2},
        "fiora": {"m_swap": pro_q2, "m_lib_guarded": pro_q2, "m_same_key": pro_q2},
        "l1": {"m_swap": pro_q1, "m_lib_guarded": pro_q1, "m_same_key": pro_q1},
    }
    weights = {"mist": 0.30, "dreams": 0.25, "fiora": 0.25, "l1": 0.20}

    # k=0.72 requires ceil(0.72 * 4) = 3 votes -> m_swap fires!
    out_72, props_72, stats_72 = run_c2_consensus_gate(
        lists,
        scores,
        weights,
        lib_max,
        formula_fn=formulas.get,
        key_fn=keys.get,
        config=C2ConsensusConfig(k_frac=0.72, margin_floor=0.10, min_active_judges=3),
    )
    assert out_72["m_swap"][0] == "Q2" and out_72["m_swap"][1] == "Q1"
    assert out_72["m_lib_guarded"][0] == "Q1"  # protected by lib_guard >= 0.825
    assert out_72["m_same_key"][0] == "Q1"  # blocked because IK_Q1 == IK_Q1
    assert [p.molecule_id for p in props_72] == ["m_swap"]
    assert stats_72["lib_guarded"] == 1 and stats_72["same_connectivity_only"] == 1

    # k=1.00 requires unanimous 4/4 votes -> zero swaps!
    out_100, props_100, _ = run_c2_consensus_gate(
        lists,
        scores,
        weights,
        lib_max,
        formula_fn=formulas.get,
        key_fn=keys.get,
        config=C2ConsensusConfig(k_frac=1.00, margin_floor=0.10, min_active_judges=3),
    )
    assert out_100["m_swap"][0] == "Q1"
    assert props_100 == []


def test_tail_fusion_invariants_and_keep_top5() -> None:
    base = [f"C{i}" for i in range(1, 9)]
    scores = {
        "m1": {"C1": 0.2, "C2": 0.1, "C3": 0.15, "C4": 0.95, "C5": 0.3, "C6": 0.2, "C7": 0.1, "C8": 0.05},
        "m2": {"C1": 0.2, "C2": 0.1, "C3": 0.12, "C4": 0.92, "C5": 0.25, "C6": 0.2, "C7": 0.1, "C8": 0.05},
    }
    w1 = {"m1": 0.6, "m2": 0.4}
    w2 = {"m1": 1.2, "m2": 0.8}  # scaling weights must leave normalized fusion invariant

    r1 = fuse_z_rrf_tail(base, scores, w1, lib_max=0.2, config=FusionConfig(beta=0.45, lock_top_k=1))
    r2 = fuse_z_rrf_tail(base, scores, w2, lib_max=0.2, config=FusionConfig(beta=0.45, lock_top_k=1))
    assert r1 == r2
    assert r1[0] == "C1"  # strict KEEP1
    assert r1[1] == "C4"  # C4 promoted cleanly within Ranks 2..8

    # Library guard returns list verbatim
    assert fuse_z_rrf_tail(base, scores, w1, lib_max=0.85) == base

    # KEEP_TOP5 strictly protects top 5 (normal mass) and top 3 (>650 Da), and rejects positive bonus
    ext_scores = {
        f"f{k}": {**{c: 0.2 for c in base}, "EXT_STRONG": 0.95, "EXT_WEAK": 0.10}
        for k in range(4)
    }
    merged_std, admitted_std = inject_keep_top5_candidates(
        base,
        ["EXT_STRONG", "EXT_WEAK"],
        ext_scores,
        key_fn=lambda s: f"K_{s}",
        lib_max=0.2,
        precursor_mz=350.0,
    )
    assert admitted_std == ["EXT_STRONG"]
    assert merged_std[:5] == base[:5]
    assert merged_std[5] == "EXT_STRONG"

    merged_hi, admitted_hi = inject_keep_top5_candidates(
        base,
        ["EXT_STRONG"],
        ext_scores,
        key_fn=lambda s: f"K_{s}",
        lib_max=0.2,
        precursor_mz=720.0,
    )
    assert admitted_hi == ["EXT_STRONG"]
    assert merged_hi[:3] == base[:3]
    assert merged_hi[3] == "EXT_STRONG"

    with pytest.raises(ValueError, match="artificial_prior_bonus must be 0.0"):
        inject_keep_top5_candidates(
            base,
            ["EXT_STRONG"],
            ext_scores,
            key_fn=lambda s: s,
            config=KeepTop5Config(artificial_prior_bonus=0.15),
        )


def test_audits_gate4_soup_parity_sources_and_picks() -> None:
    g32 = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
    g_good = g32 * 1.005
    g_bad = np.array([1.0, 2.0, -0.5, 0.1], dtype=np.float32)

    assert check_gradient_precision_cosine(g32, g_good)["passed"] is True
    assert check_gradient_precision_cosine(g32, g_bad)["passed"] is False
    assert check_gradient_precision_cosine(g32, np.array([np.nan, 0.0, 0.0, 0.0]))["passed"] is False

    sd1 = {"w": np.array([1.0, 3.0], dtype=np.float32), "step": np.array([10], dtype=np.int64)}
    sd2 = {"w": np.array([3.0, 5.0], dtype=np.float32), "step": np.array([20], dtype=np.int64)}
    souped = average_state_dicts_fp64([sd1, sd2], [0.5, 0.5])
    np.testing.assert_allclose(souped["w"], np.array([2.0, 4.0], dtype=np.float32))
    assert souped["w"].dtype == np.float32

    tr = np.array([[1.0, 0.5], [0.2, 0.8], [0.4, 0.3]])
    sv_bug = np.array([[1.0, 0.0], [0.2, 0.0], [0.4, 0.0]])
    parity = audit_train_serve_parity(["spec_sim", "fiora_cos"], tr, sv_bug)
    assert parity["passed"] is False
    assert parity["dead_at_serve"] == ["fiora_cos"]

    assert audit_dataset_sources([f"owner/ds-{i}" for i in range(31)])["passed"] is True
    assert audit_dataset_sources([f"owner/ds-{i}" for i in range(32)])["queue_stall_risk"] is True

    # Anti-Twin Pick-2 catches identical rank-1 maps even across distinct tracks
    p_a = {"submission_id": 1, "track": "public_532_blend"}
    p_b = {"submission_id": 2, "track": "np_clean_c2_consensus"}
    same_r1 = {f"m{i}": "CCO" for i in range(100)}
    res = audit_pick_pair(p_a, p_b, pick1_rank1=same_r1, pick2_rank1=same_r1)
    assert not res.passed
    assert res.rank1_agreement == 1.0
