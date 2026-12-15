"""Command-line interface for the `casmi26` evaluation, cleavage, and forensics package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from casmi26.audit import audit_pick_pair
from casmi26.cleavage import enumerate_smiles_cleavages
from casmi26.forensics import analyze_submission_ledger, format_summary_report, load_ledger
from casmi26.metric import translate_delta_to_items

DEFAULT_ROOT = Path(__file__).resolve().parents[2]


def _cmd_summary(args: argparse.Namespace) -> int:
    summary, wave_table = analyze_submission_ledger(Path(args.ledger), Path(args.cutoffs))
    if args.json:
        print(json.dumps(summary.__dict__, indent=2))
    else:
        print(format_summary_report(summary, wave_table))
    return 0


def _cmd_check_picks(args: argparse.Namespace) -> int:
    df = load_ledger(Path(args.ledger))
    by_id = {int(row["submission_id"]): row.to_dict() for _, row in df.iterrows()}
    if args.pick1 not in by_id or args.pick2 not in by_id:
        print(f"Submission ID not found in ledger: {args.pick1}, {args.pick2}", file=sys.stderr)
        return 2
    res = audit_pick_pair(by_id[args.pick1], by_id[args.pick2], n_public_eval=args.n_public)
    print(json.dumps(res.__dict__, indent=2))
    return 0 if res.passed else 1


def _cmd_delta_items(args: argparse.Namespace) -> int:
    tr = translate_delta_to_items(args.delta, n_eval=args.n_eval)
    print(json.dumps(tr.__dict__, indent=2))
    return 0


def _cmd_cleave(args: argparse.Namespace) -> int:
    levels = enumerate_smiles_cleavages(args.smiles, max_breaks=args.max_breaks)
    if levels is None:
        print(f"Invalid SMILES: {args.smiles!r}", file=sys.stderr)
        return 2
    payload = {
        "smiles": args.smiles,
        "counts": [int(len(arr)) for arr in levels],
        "level0": [round(float(x), 5) for x in levels[0]],
        "level1_sample": [round(float(x), 5) for x in levels[1][:10]] if len(levels) > 1 else [],
        "level2_count": int(len(levels[2])) if len(levels) > 2 else 0,
    }
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="casmi26",
        description="Enveda CASMI 2026 MS/MS evaluation, cleavage, and shake-up forensics CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sum = sub.add_parser("summary", help="Print verified Public-vs-Private shake-up forensics.")
    p_sum.add_argument("--ledger", default=str(DEFAULT_ROOT / "data/submissions_ledger.csv"))
    p_sum.add_argument("--cutoffs", default=str(DEFAULT_ROOT / "data/private_lb_cutoffs.json"))
    p_sum.add_argument("--json", action="store_true")
    p_sum.set_defaults(func=_cmd_summary)

    p_pick = sub.add_parser("check-picks", help="Audit a Final-2 submission pair under the Anti-Twin rule.")
    p_pick.add_argument("pick1", type=int)
    p_pick.add_argument("pick2", type=int)
    p_pick.add_argument("--ledger", default=str(DEFAULT_ROOT / "data/submissions_ledger.csv"))
    p_pick.add_argument("--n-public", type=int, default=124)
    p_pick.set_defaults(func=_cmd_check_picks)

    p_delta = sub.add_parser("delta-items", help="Translate an MRR@25 delta into equivalent molecule flips.")
    p_delta.add_argument("delta", type=float)
    p_delta.add_argument("--n-eval", type=int, default=124)
    p_delta.set_defaults(func=_cmd_delta_items)

    p_clv = sub.add_parser("cleave", help="Enumerate exact 0/1/2-bond neutral cleavage masses for a SMILES.")
    p_clv.add_argument("smiles", type=str)
    p_clv.add_argument("--max-breaks", type=int, default=2)
    p_clv.set_defaults(func=_cmd_cleave)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
