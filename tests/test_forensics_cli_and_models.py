"""Tests for submission forensics, CLI commands, chart generation, and PyTorch model modules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from casmi26.__main__ import main as cli_main
from casmi26.forensics import analyze_submission_ledger, load_cutoffs, lookup_private_rank_band
from models.gnn_mol import GNNDualEncoderModel, collate_graphs, smiles_to_graph
from models.spec_transformer import SpecTransformerDualEncoder
from models.subformula_cnn import SubformulaCNNDualEncoder
from scripts.make_charts import main as charts_main
from training.np_clean_sampling import (
    build_infold_isomer_decoy_pool,
    compute_point_and_isomer_margin_loss,
    map_library_to_instrument_token,
    sample_balanced_qtof_orbitrap_indices,
)
from training.weight_soup import average_torch_state_dicts

REPO_ROOT = Path(__file__).resolve().parent.parent
LEDGER = REPO_ROOT / "data" / "submissions_ledger.csv"
CUTOFFS = REPO_ROOT / "data" / "private_lb_cutoffs.json"


def test_verified_ledger_forensics_and_rank_bands() -> None:
    summary, wave_table = analyze_submission_ledger(LEDGER, CUTOFFS)
    assert summary.n_total == 77
    assert summary.n_scored == 74
    assert summary.n_bronze_zone == 4
    assert summary.best_private_id == 59625536
    assert summary.best_private_score == 0.376
    assert summary.best_private_public_score == 0.528
    assert summary.official_private_rank == 1899
    assert summary.official_private_score == 0.370
    assert np.isclose(summary.spearman_all, 0.5209, atol=1e-4)
    assert np.isclose(summary.spearman_pub_ge_500, 0.3355, atol=1e-4)
    assert len(wave_table) == 14

    cutoffs = load_cutoffs(CUTOFFS)
    band = lookup_private_rank_band(0.376, cutoffs)
    assert band["rank_min"] == 582 and band["medal"] == "bronze"


def test_cli_subcommands_and_chart_generation(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    rc_sum = cli_main(["summary", "--ledger", str(LEDGER), "--cutoffs", str(CUTOFFS), "--json"])
    assert rc_sum == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["best_private_id"] == 59625536

    # Twin 0.532 picks must fail check-picks (exit 1); orthogonal Bronze pair must pass (exit 0)
    assert cli_main(["check-picks", "59836127", "59836118", "--ledger", str(LEDGER)]) == 1
    _ = capsys.readouterr()
    assert cli_main(["check-picks", "59836127", "59625536", "--ledger", str(LEDGER)]) == 0
    _ = capsys.readouterr()

    assert cli_main(["delta-items", "-0.004", "--n-eval", "124"]) == 0
    delta_out = json.loads(capsys.readouterr().out)
    assert np.isclose(delta_out["rank1_to_rank2_equivalents"], -0.992)

    assert cli_main(["cleave", "c1ccccc1"]) == 0
    clv_out = json.loads(capsys.readouterr().out)
    assert clv_out["counts"][0] == 1 and clv_out["counts"][1] == 0 and clv_out["counts"][2] > 0

    assert charts_main(["--ledger", str(LEDGER), "--cutoffs", str(CUTOFFS), "--out-dir", str(tmp_path)]) == 0
    for stem in ("shakeup", "cv_vindication", "wave_attribution"):
        for theme in ("light", "dark"):
            img = tmp_path / f"{stem}-{theme}.png"
            assert img.is_file() and img.stat().st_size > 20_000


def test_clean_room_pytorch_models_and_training_utilities() -> None:
    torch.manual_seed(0)
    B, S, K, fp_dim = 2, 3, 12, 64
    peak_mz = torch.rand(B, S, K) * 300.0 + 50.0
    peak_int = torch.rand(B, S, K)
    peak_mask = torch.ones(B, S, K, dtype=torch.bool)
    scan_pmz = torch.full((B, S), 303.05)
    scan_add = torch.zeros(B, S, dtype=torch.long)
    scan_ion = torch.tensor([[0, 0, 1], [0, 1, 1]], dtype=torch.long)
    scan_ce = torch.tensor([[20.0, 40.0, -1.0], [30.0, 40.0, 60.0]])
    scan_mask = torch.ones(B, S, dtype=torch.bool)
    mol_fp = torch.randint(0, 2, (B, fp_dim)).float()
    mol_desc = torch.randn(B, 16)
    mol_elems = torch.rand(B, 10)

    # 1. SpecTransformerDualEncoder
    m_tf = SpecTransformerDualEncoder(d_model=64, n_peak_layers=1, n_scan_layers=1, fp_dim=fp_dim)
    z_s, fp_l, el_p = m_tf.spec_tower(peak_mz, peak_int, peak_mask, scan_pmz, scan_add, scan_ion, scan_ce, scan_mask)
    z_m = m_tf.mol_tower(mol_fp, mol_desc, mol_elems)
    assert z_s.shape == (B, 64) and z_m.shape == (B, 64) and fp_l.shape == (B, fp_dim) and el_p.shape == (B, 10)
    torch.testing.assert_close(z_s.norm(dim=-1), torch.ones(B), atol=1e-5, rtol=1e-5)

    # 2. SubformulaCNNDualEncoder
    m_cnn = SubformulaCNNDualEncoder(d_model=64, n_bins=500, max_mz=500.0, fp_dim=fp_dim)
    z_c, fp_c, _ = m_cnn.spec_tower(peak_mz, peak_int, peak_mask, scan_pmz, scan_add, scan_ion, scan_ce, scan_mask)
    assert z_c.shape == (B, 64) and fp_c.shape == (B, fp_dim)

    # 3. Pure-PyTorch GNNDualEncoderModel
    graphs = [smiles_to_graph("CCO"), smiles_to_graph("c1ccccc1O")]
    nx, ei, ea, bidx, ng = collate_graphs(graphs)
    m_gnn = GNNDualEncoderModel(d_model=64, gnn_hidden=64, n_gnn_layers=2, n_peak_layers=1, n_scan_layers=1)
    z_g = m_gnn.mol_tower(nx, ei, ea, bidx, ng, mol_desc, mol_elems)
    assert z_g.shape == (2, 64)
    loss = (z_g.sum() + z_s.sum() + z_c.sum())
    loss.backward()

    # 4. NP-clean domain mapping, isomer pool, margin loss & safe weight souping
    assert map_library_to_instrument_token("riken") == "QTOF"
    assert map_library_to_instrument_token("massbank") == "Orbitrap"
    with pytest.raises(ValueError, match="Banned synthetic library"):
        map_library_to_instrument_token("enveda-180")

    pool = build_infold_isomer_decoy_pool(
        mol_ik14=["IK1", "IK2", "IK3", "IK4"],
        mol_formula=["C15H10O7", "C15H10O7", "C15H10O7", "C15H10O7"],
        mol_fold=[1, 2, 0, 1],
        mol_is_synthetic=[False, False, False, True],
        val_fold=0,
    )
    assert pool == {"C15H10O7": [0, 1]}  # excludes val_fold=0 (idx 2) and synthetic e180 (idx 3)

    picks = sample_balanced_qtof_orbitrap_indices(np.array([True] * 20 + [False] * 80), n_samples=40, qtof_frac=0.35)
    assert len(picks) == 40 and len(set(picks.tolist())) == 40

    pos_cos = torch.tensor([0.2, 0.3], requires_grad=True)
    pos_ent = torch.tensor([0.15, 0.25], requires_grad=True)
    dec_ent = torch.tensor([0.20, 0.40], requires_grad=True)
    tot, brk = compute_point_and_isomer_margin_loss(pos_cos, pos_ent, dec_ent, torch.tensor([0, 1]))
    tot.backward()
    assert brk.isomer_margin > 0.0 and 0.0 <= brk.margin_violation_rate <= 1.0

    sd_a = {"w": torch.tensor([1.0, 2.0])}
    sd_b = {"w": torch.tensor([3.0, 6.0])}
    avg = average_torch_state_dicts([sd_a, sd_b], [0.5, 0.5])
    torch.testing.assert_close(avg["w"], torch.tensor([2.0, 4.0]))
