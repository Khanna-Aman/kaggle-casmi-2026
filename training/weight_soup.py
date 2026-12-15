"""Safe float64 weight souping for NP-clean forward-simulator checkpoints.

Enforces `torch.load(..., weights_only=True)` and asserts zero `NaN`/`Inf` tensors across all
floating-point parameters before writing the interpolated checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import torch


def average_torch_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
    weights: Sequence[float],
) -> dict[str, torch.Tensor]:
    """Compute a verified float64 weighted average across PyTorch `state_dict` objects."""
    if not state_dicts or len(state_dicts) != len(weights):
        raise ValueError("state_dicts and weights must be non-empty and equal length.")
    total = float(sum(weights))
    if total <= 0.0 or any(w < 0.0 for w in weights):
        raise ValueError("weights must be non-negative and sum to a positive value.")
    norm_w = [float(w) / total for w in weights]

    out: dict[str, torch.Tensor] = {}
    for key, ref in state_dicts[0].items():
        if isinstance(ref, torch.Tensor) and ref.is_floating_point():
            acc = torch.zeros_like(ref, dtype=torch.float64)
            for sd, w in zip(state_dicts, norm_w, strict=True):
                acc += w * sd[key].detach().cpu().to(torch.float64)
            t = acc.to(ref.dtype)
            if torch.isnan(t).any() or torch.isinf(t).any():
                raise ValueError(f"Non-finite values produced in averaged tensor {key!r}.")
            out[key] = t
        elif isinstance(ref, torch.Tensor):
            out[key] = ref.detach().cpu().clone()
    return out


def extract_state_dict(checkpoint: dict[str, object]) -> dict[str, torch.Tensor]:
    """Extract parameter dictionary from `model_state`, `state_dict`, or bare tensor dict."""
    if "model_state" in checkpoint and isinstance(checkpoint["model_state"], dict):
        return checkpoint["model_state"]  # type: ignore[return-value]
    if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        return checkpoint["state_dict"]  # type: ignore[return-value]
    if all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        return checkpoint  # type: ignore[return-value]
    raise ValueError("Checkpoint does not contain a recognizable tensor state_dict.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safe float64 weight souping (`weights_only=True`).")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Input checkpoint paths.")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Optional weights.")
    parser.add_argument("--output", required=True, help="Output checkpoint path.")
    args = parser.parse_args(argv)

    paths = [Path(p) for p in args.checkpoints]
    weights = args.weights if args.weights is not None else [1.0] * len(paths)
    sds = [extract_state_dict(torch.load(str(p), map_location="cpu", weights_only=True)) for p in paths]
    souped = average_torch_state_dicts(sds, weights)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": souped, "source_count": len(paths)}, out_path)
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]
    print(json.dumps({"saved": str(out_path), "n_tensors": len(souped), "sha256": digest}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
