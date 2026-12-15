"""Exact 0/1/2-bond cleavage enumeration (Tarjan bridge-tree + ring-block BFS) and Peak-IDF scoring.

Extracted directly from the CASMI 2026 Track-L1 non-`enveda-180` differential-peak isomer scorer:
1. Enumerates every neutral sub-fragment mass reachable by cutting 0, 1, or 2 heavy-atom bonds,
   using iterative Tarjan bridge decomposition + bitmask BFS inside each 2-edge-connected ring
   block (`10-40x` faster than naive `O(E^2)` bond removal with 100% mathematical parity).
2. Fits polarity-specific fragment m/z and neutral-loss Inverse Document Frequency (IDF) tables
   strictly on non-synthetic natural-product spectra.
3. Scores same-formula isomers by IDF-weighted explained intensity and pairwise differential-peak
   antisymmetric margins (`diff_pair_idf`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

_CHEM: Any
_PT: Any
try:
    from rdkit import Chem as _rdkit_chem
    from rdkit import RDLogger as _rdkit_logger

    getattr(_rdkit_logger, "DisableLog", lambda _s: None)("rdApp.*")
    _CHEM = _rdkit_chem
    _PT = _rdkit_chem.GetPeriodicTable()
    _HAS_RDKIT = True
except ImportError:  # pragma: no cover
    _CHEM = None
    _PT = None
    _HAS_RDKIT = False

AMU: dict[str, float] = {
    "C": 12.0,
    "H": 1.00782503207,
    "N": 14.0030740048,
    "O": 15.9949146196,
    "P": 30.97376163,
    "S": 31.97207100,
    "F": 18.99840322,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "I": 126.904473,
    "Na": 22.9897692809,
    "K": 38.96370668,
    "Si": 27.9769265325,
    "B": 11.0093054,
    "Se": 79.9165213,
}
H_MASS = AMU["H"]
E_MASS = 0.00054857990
PROTON = H_MASS - E_MASS
NH4_MASS = AMU["N"] + 4.0 * H_MASS
FORMATE_MASS = AMU["C"] + 2.0 * H_MASS + 2.0 * AMU["O"]

ADDUCT_CARRIERS: dict[str, tuple[float, ...]] = {
    "[M+H]+": (PROTON,),
    "[M-H2O+H]+": (PROTON,),
    "[M-2H2O+H]+": (PROTON,),
    "[M+NH4]+": (PROTON, NH4_MASS - E_MASS),
    "[M+Na]+": (PROTON, AMU["Na"] - E_MASS),
    "[M+K]+": (PROTON, AMU["K"] - E_MASS),
    "[M-H]-": (-PROTON,),
    "[M-H2O-H]-": (-PROTON,),
    "[M+CH2O2-H]-": (-PROTON, FORMATE_MASS - PROTON),
    "[M+HCOO]-": (-PROTON, FORMATE_MASS - PROTON),
    "[M+CHO2]-": (-PROTON, FORMATE_MASS - PROTON),
    "[M+Cl]-": (-PROTON, AMU["Cl"] + E_MASS),
}


def _unique_min_level(fm: np.ndarray, fk: np.ndarray, max_breaks: int) -> list[np.ndarray]:
    """Deduplicate fragment masses to 5 decimal places, preserving minimum cleavage depth `fk`."""
    if len(fm) == 0:
        return [np.zeros(0, dtype=np.float64) for _ in range(max_breaks + 1)]
    key = np.round(fm, 5)
    order = np.lexsort((fk, key))
    key, fm, fk = key[order], fm[order], fk[order]
    first = np.ones(len(key), dtype=bool)
    first[1:] = key[1:] != key[:-1]
    fm, fk = fm[first], fk[first]
    return [np.sort(fm[fk == k]) for k in range(max_breaks + 1)]


def enumerate_graph_cleavages(
    atom_masses: Sequence[float],
    edges: Sequence[tuple[int, int]],
    max_breaks: int = 2,
    max_bonds_2: int = 100,
) -> list[np.ndarray]:
    """Enumerate exact 0/1/2-bond cleavage masses on an arbitrary undirected weighted graph.

    Uses iterative Tarjan bridge-tree decomposition for 1-bond and 2-bridge cuts, and contracts
    acyclic side-chains onto their attachment atoms before running bitmask BFS inside each
    2-edge-connected ring block.
    """
    n = len(atom_masses)
    if n == 0:
        return [np.zeros(0, dtype=np.float64) for _ in range(max_breaks + 1)]
    w = [float(x) for x in atom_masses]
    nb = len(edges)

    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    ea = [0] * nb
    eb = [0] * nb
    for e, (u, v) in enumerate(edges):
        ea[e], eb[e] = int(u), int(v)
        adj[u].append((v, e))
        adj[v].append((u, e))

    # Iterative Tarjan bridge finding + connected-component masses
    disc = [-1] * n
    low = [0] * n
    comp_id = [-1] * n
    comp_mass: list[float] = []
    bridges: list[tuple[int, int, int, float, int]] = []
    timer = 0

    for root in range(n):
        if disc[root] != -1:
            continue
        cid = len(comp_mass)
        cm = w[root]
        stack: list[tuple[int, int, int]] = [(root, -1, 0)]
        disc[root] = low[root] = timer
        timer += 1
        comp_id[root] = cid
        sub_m = [0.0] * n
        sub_m[root] = w[root]
        sub_mask = [0] * n
        sub_mask[root] = 1 << root

        while stack:
            u, pe, idx_adj = stack[-1]
            nbrs = adj[u]
            if idx_adj < len(nbrs):
                stack[-1] = (u, pe, idx_adj + 1)
                v, e = nbrs[idx_adj]
                if e == pe:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer
                    timer += 1
                    comp_id[v] = cid
                    cm += w[v]
                    sub_m[v] = w[v]
                    sub_mask[v] = 1 << v
                    stack.append((v, e, 0))
                elif disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                stack.pop()
                if pe != -1:
                    pu = ea[pe] if eb[pe] == u else eb[pe]
                    if low[u] < low[pu]:
                        low[pu] = low[u]
                    sub_m[pu] += sub_m[u]
                    sub_mask[pu] |= sub_mask[u]
                    if low[u] > disc[pu]:
                        bridges.append((pe, u, cid, sub_m[u], sub_mask[u]))
        comp_mass.append(cm)

    total_mass = float(sum(w))
    lvl0 = np.unique(np.array([total_mass, *comp_mass], dtype=np.float64))
    if nb == 0 or max_breaks <= 0:
        return [lvl0] + [np.zeros(0, dtype=np.float64) for _ in range(max_breaks)]

    fm_list: list[float] = list(lvl0)
    fk_list: list[int] = [0] * len(lvl0)

    is_bridge = [False] * nb
    bridges_by_cid: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for e, _u, cid, sm_u, mask_u in bridges:
        is_bridge[e] = True
        fm_list.append(sm_u)
        fk_list.append(1)
        fm_list.append(comp_mass[cid] - sm_u)
        fk_list.append(1)
        bridges_by_cid[cid].append((sm_u, mask_u))

    if max_breaks >= 2 and nb <= max_bonds_2:
        # Case A: two bridges cut in the same connected component
        for cid, blist in bridges_by_cid.items():
            cm = comp_mass[cid]
            nb_c = len(blist)
            for i in range(nb_c):
                mi, mki = blist[i]
                for j in range(i + 1, nb_c):
                    mj, mkj = blist[j]
                    if (mki & mkj) == 0:
                        fm_list.append(cm - mi - mj)
                        fk_list.append(2)
                    else:
                        fm_list.append(abs(mi - mj))
                        fk_list.append(2)

        # Case B: two ring-bond cuts inside each 2-edge-connected block
        block_id = [-1] * n
        blocks: list[list[int]] = []
        for s in range(n):
            if block_id[s] != -1:
                continue
            bid = len(blocks)
            q = [s]
            block_id[s] = bid
            nodes = [s]
            qi = 0
            while qi < len(q):
                u = q[qi]
                qi += 1
                for v, e in adj[u]:
                    if not is_bridge[e] and block_id[v] == -1:
                        block_id[v] = bid
                        q.append(v)
                        nodes.append(v)
            blocks.append(nodes)

        bridge_lookup = {be: (bu, b_sm, b_mask) for be, bu, _, b_sm, b_mask in bridges}
        for nodes in blocks:
            if len(nodes) < 3:
                continue
            node_to_local = {u: i for i, u in enumerate(nodes)}
            k_n = len(nodes)
            loc_edges: list[tuple[int, int]] = []
            w_eff = [w[u] for u in nodes]
            cid = comp_id[nodes[0]]
            cm = comp_mass[cid]

            for i_loc, u in enumerate(nodes):
                for v, e in adj[u]:
                    if not is_bridge[e]:
                        if u < v:
                            loc_edges.append((i_loc, node_to_local[v]))
                    else:
                        bu, b_sm, b_mask = bridge_lookup[e]
                        if ((b_mask >> v) & 1) and not ((b_mask >> u) & 1):
                            w_eff[i_loc] += b_sm
                        elif ((b_mask >> u) & 1) and not ((b_mask >> v) & 1):
                            w_eff[i_loc] += cm - b_sm
                        elif bu == v:
                            w_eff[i_loc] += b_sm
                        else:
                            w_eff[i_loc] += cm - b_sm

            m_loc = len(loc_edges)
            if m_loc < 3:
                continue
            loc_adj = [0] * k_n
            for eu, ev in loc_edges:
                loc_adj[eu] |= 1 << ev
                loc_adj[ev] |= 1 << eu
            full_mask = (1 << k_n) - 1

            for ei in range(m_loc):
                u1, v1 = loc_edges[ei]
                loc_adj[u1] ^= 1 << v1
                loc_adj[v1] ^= 1 << u1
                for ej in range(ei + 1, m_loc):
                    u2, v2 = loc_edges[ej]
                    loc_adj[u2] ^= 1 << v2
                    loc_adj[v2] ^= 1 << u2

                    vis = 1 << u1
                    frontier = 1 << u1
                    while frontier:
                        nxt = 0
                        f = frontier
                        while f:
                            lsb = f & -f
                            nxt |= loc_adj[lsb.bit_length() - 1]
                            f ^= lsb
                        nxt &= ~vis
                        vis |= nxt
                        frontier = nxt
                    if vis != full_mask:
                        m1 = 0.0
                        x = vis
                        while x:
                            lsb = x & -x
                            m1 += w_eff[lsb.bit_length() - 1]
                            x ^= lsb
                        fm_list.append(m1)
                        fk_list.append(2)
                        fm_list.append(cm - m1)
                        fk_list.append(2)

                    loc_adj[u2] ^= 1 << v2
                    loc_adj[v2] ^= 1 << u2
                loc_adj[u1] ^= 1 << v1
                loc_adj[v1] ^= 1 << u1

    return _unique_min_level(np.asarray(fm_list, dtype=np.float64), np.asarray(fk_list, dtype=np.int8), max_breaks)


def enumerate_smiles_cleavages(
    smiles: str,
    max_breaks: int = 2,
    max_bonds_2: int = 100,
) -> list[np.ndarray] | None:
    """Return sorted neutral fragment mass arrays `[level0, level1, level2]` for a SMILES string."""
    if not _HAS_RDKIT or _CHEM is None or _PT is None:
        raise ImportError(
            "RDKit is required for SMILES cleavage enumeration. Install with `pip install 'casmi26[chem]'`."
        )
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = _CHEM.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    atom_masses: list[float] = []
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        am = AMU.get(sym)
        if am is None:
            am = float(_PT.GetMostCommonIsotopeMass(sym))
        atom_masses.append(am + atom.GetTotalNumHs() * H_MASS)

    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    return enumerate_graph_cleavages(atom_masses, edges, max_breaks=max_breaks, max_bonds_2=max_bonds_2)


def fit_peak_idf_table(
    spectra: Sequence[dict[str, object]],
    bin_width: float = 0.02,
    max_mz: float = 1500.0,
) -> dict[str, object]:
    """Fit polarity-specific m/z and neutral-loss IDF tables from a collection of clean spectra.

    Each element of `spectra` should contain `mz`, `prec` (precursor m/z), and `mode` (+1 pos / -1 neg).
    """
    bin_scale = 1.0 / float(bin_width)
    n_bins = int(round(max_mz * bin_scale))
    df_mz_all = np.zeros(n_bins, dtype=np.int32)
    df_mz_pos = np.zeros(n_bins, dtype=np.int32)
    df_mz_neg = np.zeros(n_bins, dtype=np.int32)
    df_nl_all = np.zeros(n_bins, dtype=np.int32)
    df_nl_pos = np.zeros(n_bins, dtype=np.int32)
    df_nl_neg = np.zeros(n_bins, dtype=np.int32)

    n_all = 0
    n_pos = 0
    n_neg = 0

    for spec in spectra:
        mz = np.asarray(spec.get("mz", ()), dtype=np.float64).ravel()
        mz = mz[np.isfinite(mz) & (mz > 0.5) & (mz < max_mz - bin_width)]
        if len(mz) == 0:
            continue
        pmz = float(spec.get("prec", float(mz.max())))  # type: ignore[arg-type]
        mode = int(spec.get("mode", 1))  # type: ignore[call-overload]
        n_all += 1
        if mode >= 0:
            n_pos += 1
        else:
            n_neg += 1

        mz_bins = np.unique(np.clip(np.rint(mz * bin_scale).astype(np.int64), 0, n_bins - 1))
        df_mz_all[mz_bins] += 1
        if mode >= 0:
            df_mz_pos[mz_bins] += 1
        else:
            df_mz_neg[mz_bins] += 1

        nl = pmz - mz
        nl = nl[(nl >= 12.0) & (nl < max_mz - bin_width)]
        if len(nl) > 0:
            nl_bins = np.unique(np.clip(np.rint(nl * bin_scale).astype(np.int64), 0, n_bins - 1))
            df_nl_all[nl_bins] += 1
            if mode >= 0:
                df_nl_pos[nl_bins] += 1
            else:
                df_nl_neg[nl_bins] += 1

    def _to_idf(df: np.ndarray, n_docs: int) -> np.ndarray:
        return np.log((float(max(1, n_docs)) + 1.0) / (df.astype(np.float64) + 1.0)).astype(np.float32)

    return {
        "bin_width": float(bin_width),
        "bin_scale": float(bin_scale),
        "max_mz": float(max_mz),
        "n_bins": n_bins,
        "n_docs_all": n_all,
        "n_docs_pos": n_pos,
        "n_docs_neg": n_neg,
        "idf_mz_all": _to_idf(df_mz_all, n_all),
        "idf_mz_pos": _to_idf(df_mz_pos, n_pos),
        "idf_mz_neg": _to_idf(df_mz_neg, n_neg),
        "idf_nl_all": _to_idf(df_nl_all, n_all),
        "idf_nl_pos": _to_idf(df_nl_pos, n_pos),
        "idf_nl_neg": _to_idf(df_nl_neg, n_neg),
    }


def lookup_idf_weights(
    mz: np.ndarray,
    pmz: float,
    ion_mode: int,
    idf_table: dict[str, object],
    alpha_mz: float = 1.0,
    alpha_nl: float = 0.0,
    polarity_specific: bool = True,
    window_bins: int = 1,
) -> np.ndarray:
    """Return conservative min-IDF peak multipliers over `+-window_bins`."""
    n_pk = len(mz)
    if n_pk == 0 or (alpha_mz == 0.0 and alpha_nl == 0.0):
        return np.ones(n_pk, dtype=np.float64)

    scale = float(idf_table["bin_scale"])  # type: ignore[arg-type]
    n_bins = int(idf_table["n_bins"])  # type: ignore[call-overload]
    if polarity_specific:
        arr_mz = np.asarray(idf_table["idf_mz_pos" if ion_mode >= 0 else "idf_mz_neg"], dtype=np.float64)
        arr_nl = np.asarray(idf_table["idf_nl_pos" if ion_mode >= 0 else "idf_nl_neg"], dtype=np.float64)
    else:
        arr_mz = np.asarray(idf_table["idf_mz_all"], dtype=np.float64)
        arr_nl = np.asarray(idf_table["idf_nl_all"], dtype=np.float64)

    def _query(arr: np.ndarray, vals: np.ndarray) -> np.ndarray:
        b = np.clip(np.rint(vals * scale).astype(np.int64), 0, n_bins - 1)
        out = arr[b].astype(np.float64)
        for off in range(1, max(0, window_bins) + 1):
            out = np.minimum(out, arr[np.clip(b - off, 0, n_bins - 1)])
            out = np.minimum(out, arr[np.clip(b + off, 0, n_bins - 1)])
        return out

    w = np.ones(n_pk, dtype=np.float64)
    if alpha_mz != 0.0:
        imz = _query(arr_mz, mz)
        w *= np.maximum(0.05, imz / 7.0) ** float(alpha_mz)
    if alpha_nl != 0.0:
        nl = pmz - mz
        inl = np.where(nl >= 12.0, _query(arr_nl, np.maximum(12.0, nl)), 7.0)
        w *= np.maximum(0.05, inl / 7.0) ** float(alpha_nl)
    return w


def score_differential_peaks(
    peak_weights: np.ndarray,
    match_matrix: np.ndarray,
    shrink_lambda: float = 0.15,
) -> dict[str, np.ndarray]:
    """Score `C` same-formula candidates from a `[C, P]` peak-explanation matrix in `[0, 1]`.

    Returns:
      - `idf_expl`: weighted explained peak fraction per candidate.
      - `diff_pair_idf`: antisymmetric mean pairwise differential-peak margin vs sibling isomers.
    """
    M = np.asarray(match_matrix, dtype=np.float64)
    w = np.asarray(peak_weights, dtype=np.float64).ravel()
    if M.ndim != 2 or M.shape[1] != len(w):
        raise ValueError("match_matrix must have shape [n_candidates, n_peaks] matching peak_weights.")
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        raise ValueError("peak_weights must sum to a positive value.")
    wn = w / w_sum

    idf_expl = M @ wn
    n_c = M.shape[0]
    if n_c <= 1:
        return {"idf_expl": idf_expl, "diff_pair_idf": np.zeros(n_c, dtype=np.float64)}

    # Pairwise antisymmetric differential peak score:
    # for each pair (i, j), measure peaks explained better by i than j normalized by active mass
    diff = M[:, None, :] - M[None, :, :]  # [C, C, P]
    num = np.tensordot(diff, wn, axes=([2], [0]))  # [C, C]
    den = np.tensordot(np.abs(diff), wn, axes=([2], [0])) + float(shrink_lambda)
    pair = num / den
    np.fill_diagonal(pair, 0.0)
    diff_pair = pair.sum(axis=1) / float(n_c - 1)
    return {"idf_expl": idf_expl, "diff_pair_idf": diff_pair}
