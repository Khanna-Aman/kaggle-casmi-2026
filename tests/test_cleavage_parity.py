"""Mathematical parity tests for Tarjan bridge-tree + ring-block 0/1/2-bond cleavage & Peak-IDF."""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest
from rdkit import Chem

from casmi26.cleavage import (
    AMU,
    H_MASS,
    enumerate_graph_cleavages,
    enumerate_smiles_cleavages,
    fit_peak_idf_table,
    lookup_idf_weights,
    score_differential_peaks,
)


def _brute_force_cleavages(atom_masses: list[float], edges: list[tuple[int, int]]) -> list[np.ndarray]:
    """Reference O(E^2 * (V+E)) brute-force bond-removal enumerator for exact parity testing."""
    n = len(atom_masses)
    nb = len(edges)

    def component_masses(removed: set[int]) -> list[float]:
        adj: list[list[int]] = [[] for _ in range(n)]
        for idx, (u, v) in enumerate(edges):
            if idx not in removed:
                adj[u].append(v)
                adj[v].append(u)
        vis = [False] * n
        out: list[float] = []
        for s in range(n):
            if vis[s]:
                continue
            q = deque([s])
            vis[s] = True
            cm = 0.0
            while q:
                u = q.popleft()
                cm += atom_masses[u]
                for v in adj[u]:
                    if not vis[v]:
                        vis[v] = True
                        q.append(v)
            out.append(cm)
        return out

    base_comps = component_masses(set())
    min_depth: dict[float, int] = {}
    for m in [sum(atom_masses), *base_comps]:
        min_depth[round(m, 5)] = 0

    for e1 in range(nb):
        for m in component_masses({e1}):
            k = round(m, 5)
            if k not in min_depth:
                min_depth[k] = 1

    for e1 in range(nb):
        for e2 in range(e1 + 1, nb):
            for m in component_masses({e1, e2}):
                k = round(m, 5)
                if k not in min_depth:
                    min_depth[k] = 2

    levels = [np.sort(np.array([m for m, d in min_depth.items() if d == lvl], dtype=np.float64)) for lvl in range(3)]
    return levels


@pytest.mark.parametrize(
    ("name", "smiles"),
    [
        ("linear_hexane", "CCCCCC"),
        ("branched_alcohol", "CC(C)CC(O)CC"),
        ("benzene", "c1ccccc1"),
        ("naphthalene", "c1ccc2ccccc2c1"),
        ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ("quercetin", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"),
        ("bridged_norbornane", "C1CC2CCC1C2"),
        ("disconnected_salt", "CC(=O)[O-].[Na+]"),
    ],
)
def test_bridge_tree_exact_parity_with_brute_force(name: str, smiles: str) -> None:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, name
    pt = Chem.GetPeriodicTable()
    atom_masses = [
        (AMU.get(a.GetSymbol()) or pt.GetMostCommonIsotopeMass(a.GetSymbol())) + a.GetTotalNumHs() * H_MASS
        for a in mol.GetAtoms()
    ]
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]

    fast = enumerate_graph_cleavages(atom_masses, edges, max_breaks=2)
    ref = _brute_force_cleavages(atom_masses, edges)
    via_smiles = enumerate_smiles_cleavages(smiles, max_breaks=2)
    assert via_smiles is not None

    for lvl in range(3):
        np.testing.assert_allclose(np.round(fast[lvl], 5), ref[lvl], atol=1e-5, err_msg=f"{name} lvl={lvl}")
        np.testing.assert_allclose(fast[lvl], via_smiles[lvl], atol=1e-9)


def test_peak_idf_and_differential_peak_scoring() -> None:
    # Peak 100.0 appears in every spectrum (ubiquitous); peak 151.0 is rare & diagnostic
    corpus = [{"mz": [100.0, 120.0], "prec": 300.0, "mode": 1} for _ in range(50)]
    corpus.append({"mz": [100.0, 151.0], "prec": 300.0, "mode": 1})

    table = fit_peak_idf_table(corpus, bin_width=0.02, max_mz=500.0)
    weights = lookup_idf_weights(np.array([100.0, 151.0]), pmz=300.0, ion_mode=1, idf_table=table)
    assert weights[1] > weights[0] * 3.0

    # Candidate 0 explains the rare diagnostic peak 151.0; Candidate 1 explains only ubiquitous 100.0
    match_matrix = np.array(
        [
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
        ]
    )
    scores = score_differential_peaks(weights, match_matrix)
    assert scores["idf_expl"][0] > scores["idf_expl"][1] > scores["idf_expl"][2]
    assert scores["diff_pair_idf"][0] > scores["diff_pair_idf"][1] > scores["diff_pair_idf"][2]
    assert np.isclose(float(scores["diff_pair_idf"].sum()), 0.0, atol=1e-12)
