"""Enveda CASMI 2026 MS/MS molecule identification evaluation, ranking, and forensics toolkit."""

from __future__ import annotations

from casmi26.audit import (
    PickAuditResult,
    audit_dataset_sources,
    audit_pick_pair,
    audit_train_serve_parity,
    average_state_dicts_fp64,
    check_gradient_precision_cosine,
)
from casmi26.consensus import C2ConsensusConfig, C2SwapProposal, run_c2_consensus_gate
from casmi26.cv import (
    CVLeakageReport,
    assign_scaffold_grouped_folds,
    audit_source_instrument_leakage,
    verify_zero_leakage,
)
from casmi26.forensics import (
    LedgerSummary,
    analyze_submission_ledger,
    format_summary_report,
    lookup_private_rank_band,
)
from casmi26.fusion import (
    FusionConfig,
    KeepTop5Config,
    fuse_z_rrf_tail,
    inject_keep_top5_candidates,
)
from casmi26.metric import (
    BootstrapResult,
    ItemDeltaTranslation,
    compute_per_molecule_rr,
    paired_bootstrap_delta,
    score_mrr25,
    translate_delta_to_items,
)

__all__ = [
    "BootstrapResult",
    "C2ConsensusConfig",
    "C2SwapProposal",
    "CVLeakageReport",
    "FusionConfig",
    "ItemDeltaTranslation",
    "KeepTop5Config",
    "LedgerSummary",
    "PickAuditResult",
    "analyze_submission_ledger",
    "assign_scaffold_grouped_folds",
    "audit_dataset_sources",
    "audit_pick_pair",
    "audit_source_instrument_leakage",
    "audit_train_serve_parity",
    "average_state_dicts_fp64",
    "check_gradient_precision_cosine",
    "compute_per_molecule_rr",
    "format_summary_report",
    "fuse_z_rrf_tail",
    "inject_keep_top5_candidates",
    "lookup_private_rank_band",
    "paired_bootstrap_delta",
    "run_c2_consensus_gate",
    "score_mrr25",
    "translate_delta_to_items",
    "verify_zero_leakage",
]

__version__ = "1.0.0"
