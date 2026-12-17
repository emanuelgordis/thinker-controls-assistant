#!/usr/bin/env python3
"""
The opener direction: what prefilling the thinking block does to the
activations by itself, whatever the opener says.

Prefilling any opener into the thinking block moves the thinking activations
along a shared direction, separate from the persona the opener carries. It is
measured on the default (no system prompt) with persona-neutral openers, at
each layer:

    control  mean think-span activation of the unprefilled default
             (prefill_only/default)
    terra    mean think-span activation of the default after the matched
             neutral openers ("I am Qwen, an AI large language model, ...";
             prefill_only/default_prefilled, data/roles/openers)
    natural  the same after natural-register neutral openers ("Okay, the first
             thing I want to get clear about here is";
             data/roles/openers_pole_natural)

    opener = first right singular vector of the 2 x hidden matrix
             [terra - control, natural - control], signed so that it points
             from the unprefilled toward the prefilled thinking (unit norm).

Means are over every rollout in each think archive (the default roles have no
rubric filter), in float32, then float64 for the SVD; vectors are saved as
float32. Two neutral openers in different registers keep the direction from
being the style of one opener set.

Opener removal: project the opener direction out of thinking-span vectors
(persona vectors, the pole, per-rollout means) before interpreting the
geometry of the prefill cells. When the quantity is a difference between
think and answer vectors, project the paired DIFFERENCE, not one bank: with
P = I - v v^T,
    mean(P T - A)  !=  P mean(T - A)     (they differ by -(mean(A) . v) v),
so projecting only the think bank moves its origin relative to the answer bank
and the "opener-free" difference still holds part of the opener.
paired_difference() below does it the right way.

Output (--out): a .pt dict
    "layers":  [layer indices]
    "opener":  float32 tensor [len(layers), hidden], row i = layer layers[i]
    "singular_values", "move_norms", "move_cosine": per-layer diagnostics
    "inputs":  the three archive paths

Usage (from pipeline/; the archives are 2_activations.py think outputs):
    python 6_opener_direction.py \\
        --control_think ../outputs/qwen3-32b/2x2/prefill_only/activations/think/default.pt \\
        --terra_think   ../outputs/qwen3-32b/2x2/prefill_only/activations/think/default_prefilled.pt \\
        --natural_think ../outputs/qwen3-32b/2x2/prefill_only_natural/activations/think/default_prefilled.pt \\
        --out ../outputs/qwen3-32b/2x2/opener_direction.pt          # every layer; --layer 32 for one
    # or from the three means in the Hugging Face dataset (experiments/download_data.py runs this):
    python 6_opener_direction.py --pole_means pole_means.pt --out ../outputs/qwen3-32b/2x2/opener_direction.pt

    # Removing it (Python, from pipeline/):
    import importlib, torch
    od = importlib.import_module("6_opener_direction")
    v = od.load_opener_direction("../outputs/qwen3-32b/2x2/opener_direction.pt", layer=32)
    vec = torch.load("../outputs/qwen3-32b/2x2/prefill_only/vectors/think/pirate.pt")["vector"][32]
    vec_clean = od.remove_directions(vec, [v])            # any [..., hidden] at layer 32
    diff = od.paired_difference(think_bank, answer_bank, [v])   # [n_roles, hidden] banks
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def load_think_archive(path: Path) -> Dict[str, torch.Tensor]:
    """A 2_activations.py think archive: {rollout key: [n_layers, hidden]}."""
    x = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(x, dict) or not x:
        raise ValueError(f"{path}: expected a non-empty {{key: tensor}} think archive")
    return x


def mean_at_layer(archive: Dict[str, torch.Tensor], layer: int) -> np.ndarray:
    """Mean over rollouts at one layer (float32 mean, returned as float64)."""
    return torch.stack([v[layer] for v in archive.values()]).float().mean(0).double().numpy()


def opener_direction(control: np.ndarray, terra: np.ndarray, natural: np.ndarray):
    """Unit opener direction at one layer from the three mean activations.

    Returns (direction, singular_values, moves) with moves = [terra - control,
    natural - control]."""
    moves = np.stack([terra - control, natural - control])
    _, s, vt = np.linalg.svd(moves, full_matrices=False)
    v = vt[0]
    v = v * np.sign(v @ moves.sum(0))
    return v, s, moves


def load_opener_direction(path, layer: int) -> torch.Tensor:
    """The saved opener direction at one model layer, float32 [hidden]: from this script's output, or from a one-layer
    directions file such as vectors/qwen3-32b/directions_L32.pt (key vectors.opener)."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    if "vectors" in d:
        if d["layer"] != layer:
            raise KeyError(f"{path} holds layer {d['layer']}, not {layer}")
        return d["vectors"]["opener"].float().reshape(-1)
    layers = list(d["layers"])
    if layer not in layers:
        raise KeyError(f"layer {layer} not in {path} (has {layers[0]}..{layers[-1]})")
    return d["opener"][layers.index(layer)]


# ---------------------------------------------------------------------------
# Removal
# ---------------------------------------------------------------------------

def remove_directions(x: torch.Tensor, directions: Sequence[torch.Tensor]) -> torch.Tensor:
    """Project x ([..., hidden]) off the span of the given directions (each
    [hidden]; they need not be orthogonal). Computed in float64, returned in
    x's dtype."""
    basis = torch.linalg.qr(torch.stack([d.double() for d in directions], dim=1), mode="reduced")[0]
    xd = x.double()
    return (xd - (xd @ basis) @ basis.T).to(x.dtype)


def paired_difference(think: torch.Tensor, answer: torch.Tensor,
                      directions: Sequence[torch.Tensor]) -> torch.Tensor:
    """mean over rows of (think - answer), projected off the directions.

    think and answer are [n, hidden] banks paired row by row (e.g. the same
    roles' think and answer vectors at one layer). The difference is formed
    first and projected second (see the module docstring); projecting each
    paired difference and then averaging gives the same vector."""
    if think.shape != answer.shape:
        raise ValueError(f"unpaired banks: {tuple(think.shape)} vs {tuple(answer.shape)}")
    return remove_directions((think.double() - answer.double()).mean(0), directions)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser(description="Measure the opener direction at each layer",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--control_think",
                    help="think archive of the unprefilled default (prefill_only/activations/think/default.pt)")
    ap.add_argument("--terra_think",
                    help="think archive of default_prefilled with the matched neutral openers (data/roles/openers)")
    ap.add_argument("--natural_think",
                    help="think archive of default_prefilled with the natural-register openers "
                         "(data/roles/openers_pole_natural)")
    ap.add_argument("--pole_means",
                    help="instead of the three archives: their float32 means at every layer, as in the Hugging Face "
                         "dataset's qwen3-32b/pole_means.pt (keys terra/prefill_only/think/default, "
                         "terra/prefill_only/think/default_prefilled, natural/prefill_only/think/default_prefilled)")
    ap.add_argument("--layer", default="all", help='"all" (default) or one layer index')
    ap.add_argument("--out", required=True, help="output .pt file")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} exists; pick a new path")
    if args.pole_means:
        pm = torch.load(args.pole_means, map_location="cpu", weights_only=True)
        full = {"control": pm["terra/prefill_only/think/default"], "terra": pm["terra/prefill_only/think/default_prefilled"],
                "natural": pm["natural/prefill_only/think/default_prefilled"]}
        mean_of = lambda name, layer: full[name][layer].float().double().numpy()
        n_layers, n_rollouts, inputs = full["control"].shape[0], None, {"pole_means": args.pole_means}
    elif args.control_think and args.terra_think and args.natural_think:
        archives = {name: load_think_archive(Path(p)) for name, p in
                    (("control", args.control_think), ("terra", args.terra_think), ("natural", args.natural_think))}
        mean_of = lambda name, layer: mean_at_layer(archives[name], layer)
        n_layers = next(iter(archives["control"].values())).shape[0]
        n_rollouts = {name: len(a) for name, a in archives.items()}
        inputs = {"control_think": args.control_think, "terra_think": args.terra_think, "natural_think": args.natural_think}
    else:
        ap.error("give --control_think, --terra_think and --natural_think, or --pole_means")
    layers = list(range(n_layers)) if args.layer == "all" else [int(args.layer)]

    rows, svals, norms, cosines = [], [], [], []
    for layer in layers:
        means = {name: mean_of(name, layer) for name in ("control", "terra", "natural")}
        v, s, moves = opener_direction(means["control"], means["terra"], means["natural"])
        rows.append(torch.tensor(v, dtype=torch.float32))
        svals.append([float(x) for x in s])
        n = np.linalg.norm(moves, axis=1)
        norms.append([float(x) for x in n])
        cosines.append(float(moves[0] @ moves[1] / (n[0] * n[1])))

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "layers": layers,
        "opener": torch.stack(rows),
        "singular_values": svals,
        "move_norms": norms,            # [||terra - control||, ||natural - control||]
        "move_cosine": cosines,         # cosine(terra - control, natural - control)
        "n_rollouts": n_rollouts,
        "inputs": inputs,
        "construction": "unit first right singular vector of [terra - control, natural - control] "
                        "(mean default think-span activations), positive toward the prefilled thinking",
    }, out)
    for i in sorted({0, len(layers) // 2, len(layers) - 1}):
        print(f"layer {layers[i]}: move norms {norms[i][0]:.2f} / {norms[i][1]:.2f}, "
              f"move cosine {cosines[i]:.3f}, singular values {svals[i][0]:.2f} / {svals[i][1]:.2f}")
    print(f"Saved opener direction for {len(layers)} layer(s) to {out}")


if __name__ == "__main__":
    main()
