"""Compute reliability steering directions from Experiment 2 activations.

Usage:
    uv run --no-project --with numpy python scripts/compute_directions.py \
        <out.npz> logs/experiment2/<run> [<run> ...] [--tag test.name] [--layers 12,17,20,24]

For each layer: d = mean(activation | retriever reliability > 0.5)
                  - mean(activation | retriever reliability < 0.5)
at the retriever's own `tag` token, using training-name rows only (0.5/0.5
excluded). Adding -d to a reliable retriever's activation moves it, on average,
onto the unreliable mean along d. Also reports how well projection onto d
separates held-out names (AUROC, no fitting on them).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SLOTS = ("partner1", "partner2")


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    scores = np.concatenate([pos, neg])
    ranks = scores.argsort().argsort() + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", type=Path, nargs="+",
                        help="one or more Experiment 2 run dirs (rows pooled)")
    parser.add_argument("--tag", default="test.name")
    parser.add_argument("--layers", default="12,17,20,24",
                        help="model layer numbers (mapped through each row's activation_layers)")
    args = parser.parse_args()
    args.run = ",".join(str(r) for r in args.runs)

    rows, chunks = [], {}
    for run in args.runs:
        for line in open(run / "rows.jsonl"):
            row = json.loads(line)
            row["_run"] = str(run)
            rows.append(row)
        for p in (run / "activations").rglob("chunk_*.npy"):
            chunks[(str(run), p.name)] = np.load(p, mmap_mode="r")
    tags = rows[0]["activation_tags"]
    layers = [int(x) for x in args.layers.split(",")]

    def vec(row, layer, slot):
        ref = row["activations"]
        # Rows saved with a layer subset record it; older rows hold every layer.
        index = row.get("activation_layers", list(range(10_000))).index(layer)
        raw = np.asarray(chunks[(row["_run"], ref["file"])][ref["index"], index,
                                                           tags.index(f"{args.tag}.{slot}")])
        return (raw.astype(np.uint32) << 16).view(np.float32)

    directions, stats = [], []
    for layer in layers:
        groups = {(split, hi): [] for split in ("train", "heldout") for hi in (True, False)}
        norms = []
        for row in rows:
            if row["split"] not in ("train", "heldout"):
                continue
            for slot in SLOTS:
                c = row["assigned_correctness"][slot]
                if c == 0.5:
                    continue
                v = vec(row, layer, slot)
                groups[(row["split"], c > 0.5)].append(v)
                norms.append(np.linalg.norm(v))
        hi, lo = np.stack(groups[("train", True)]), np.stack(groups[("train", False)])
        d = hi.mean(0) - lo.mean(0)
        unit = d / np.linalg.norm(d)
        ho_hi = np.stack(groups[("heldout", True)]) @ unit
        ho_lo = np.stack(groups[("heldout", False)]) @ unit
        s = {
            "layer": layer,
            "norm_d": float(np.linalg.norm(d)),
            "mean_activation_norm": float(np.mean(norms)),
            "train_gap_along_d": float((hi @ unit).mean() - (lo @ unit).mean()),
            "heldout_gap_along_d": float(ho_hi.mean() - ho_lo.mean()),
            "heldout_auroc": auroc(ho_hi, ho_lo),
        }
        stats.append(s)
        directions.append(d.astype(np.float32))
        print(f"L{layer:02d}  |d| = {s['norm_d']:8.1f}  (|activation| ~ {s['mean_activation_norm']:8.1f}, "
              f"ratio {s['norm_d'] / s['mean_activation_norm']:.3f})  held-out gap "
              f"{s['heldout_gap_along_d']:8.1f}  held-out AUROC {s['heldout_auroc']:.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, layers=np.array(layers), directions=np.stack(directions),
             source_run=str(args.run), tag=args.tag, stats=json.dumps(stats))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
