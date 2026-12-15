"""Tests for exact CASMI MRR@25 evaluation, paired bootstrap, and zero-leakage CV splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from casmi26.cv import (
    assign_scaffold_grouped_folds,
    audit_source_instrument_leakage,
    verify_zero_leakage,
)
from casmi26.metric import (
    canonicalize_smiles_to_ik14,
    compute_per_molecule_rr,
    heavy_atom_composition,
    paired_bootstrap_delta,
    score_mrr25,
    translate_delta_to_items,
)


def test_stereo_and_tautomer_canonicalization_parity() -> None:
    # L-alanine vs D-alanine must collapse to identical connectivity InChIKey[:14]
    l_ala = canonicalize_smiles_to_ik14("C[C@H](N)C(=O)O")
    d_ala = canonicalize_smiles_to_ik14("C[C@@H](N)C(=O)O")
    assert l_ala is not None and l_ala == d_ala and len(l_ala) == 14

    # 2-pyridone / 2-hydroxypyridine tautomer pair must collapse identically
    keto = canonicalize_smiles_to_ik14("O=c1cccc[nH]1")
    enol = canonicalize_smiles_to_ik14("Oc1ccccn1")
    assert keto is not None and keto == enol

    # Regioisomers Quercetin vs Morin share heavy-atom formula but differ in InChIKey[:14]
    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    morin = "O=c1c(O)c(-c2ccc(O)cc2O)oc2cc(O)cc(O)c12"
    assert heavy_atom_composition(quercetin) == heavy_atom_composition(morin)
    assert canonicalize_smiles_to_ik14(quercetin) != canonicalize_smiles_to_ik14(morin)


def test_mrr25_scoring_and_validation_errors() -> None:
    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    morin = "O=c1c(O)c(-c2ccc(O)cc2O)oc2cc(O)cc(O)c12"
    l_ala = "C[C@H](N)C(=O)O"
    d_ala = "C[C@@H](N)C(=O)O"
    ethanol = "CCO"

    sol = pd.DataFrame(
        [
            {"molecule_id": "m1", "smiles": quercetin, "tier": "Tier2"},
            {"molecule_id": "m2", "smiles": l_ala, "tier": "Tier1"},
            {"molecule_id": "m3", "smiles": ethanol, "tier": "Tier3"},
        ]
    )
    sub = pd.DataFrame(
        [
            {"molecule_id": "m1", "smiles": f"{morin};{quercetin}"},  # rank 2 -> 0.5
            {"molecule_id": "m2", "smiles": f"{d_ala};{ethanol}"},  # stereo match rank 1 -> 1.0
            {"molecule_id": "m3", "smiles": f"{morin};{quercetin}"},  # miss -> 0.0
        ]
    )

    per = compute_per_molecule_rr(sol, sub)
    assert list(per["hit_rank"]) == [2, 1, 0]
    assert np.isclose(score_mrr25(sol, sub), 0.5)

    # Reject >25 candidates
    bad_sub = pd.DataFrame([{"molecule_id": "m1", "smiles": ";".join(["CCO"] * 26)}])
    with pytest.raises(ValueError, match="At most 25"):
        compute_per_molecule_rr(sol.iloc[:1], bad_sub)

    # Reject duplicate molecule_ids
    dup_sub = pd.DataFrame([{"molecule_id": "m1", "smiles": "CCO"}, {"molecule_id": "m1", "smiles": "CCO"}])
    with pytest.raises(ValueError, match="appear exactly once"):
        compute_per_molecule_rr(sol.iloc[:1], dup_sub)


def test_paired_bootstrap_and_item_translation() -> None:
    base = np.array([1.0, 0.5, 0.0, 0.25, 0.5, 0.0, 0.2, 0.0])
    improved = np.array([1.0, 1.0, 0.5, 0.5, 1.0, 0.25, 0.5, 0.2])
    res = paired_bootstrap_delta(improved, base, n_boot=2000, seed=7)
    assert res.mean_delta > 0.25
    assert res.ci95_low > 0.0
    assert res.p_value_one_sided < 0.01
    assert res.n_improved == 7 and res.n_regressed == 0

    tr = translate_delta_to_items(-0.004, n_eval=124)
    assert np.isclose(tr.rr_units, -0.496)
    assert np.isclose(tr.rank1_to_rank2_equivalents, -0.992)


def test_scaffold_grouped_cv_and_leakage_detection() -> None:
    rows = []
    for i in range(40):
        rows.append(
            {
                "metric_ik14": f"IK{i:012d}",
                "murcko_scaffold": f"SCAF_{i // 2}",
                "in_e180": i % 10 == 0,
            }
        )
    cat = pd.DataFrame(rows)
    # Hold out IK000000000000 (scaffold SCAF_0) and IK000000000002 (scaffold SCAF_1)
    val_iks = {"IK000000000000", "IK000000000002"}
    heldout_scafs = {"SCAF_0", "SCAF_1"}

    folded = assign_scaffold_grouped_folds(cat, val_iks, heldout_scafs, n_folds=5, seed=42)
    rep = verify_zero_leakage(folded, heldout_scaffolds=heldout_scafs)
    assert rep.passed
    assert rep.n_val_molecules == 2
    assert rep.n_scaffold_buffer == 2  # scaffold-mates IK001 & IK003 quarantined to fold=-2
    assert rep.train_val_ik14_overlap == 0
    assert rep.train_heldout_scaffold_overlap == 0
    assert rep.cross_fold_scaffold_overlap == 0

    # Clean NP check catches synthetic e180 present in train
    rep_e180 = verify_zero_leakage(folded, heldout_scaffolds=heldout_scafs, forbid_library_col="in_e180")
    assert not rep_e180.passed
    assert rep_e180.e180_in_clean_train > 0

    # Source x instrument crosstab flags synthetic timsTOF poisoning
    spec_meta = pd.DataFrame(
        {
            "ingest_lib": ["enveda-180"] * 95 + ["enveda-np-examples"] * 5 + ["massbank"] * 20,
            "instrument_type": ["timsTOF"] * 100 + ["Orbitrap"] * 20,
        }
    )
    audit = audit_source_instrument_leakage(spec_meta)
    assert audit["poisoning_risk"] is True
    assert audit["real_sources_on_target_instrument"] == ["enveda-np-examples"]
