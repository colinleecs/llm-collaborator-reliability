"""Causal-tracing analysis (Gemma 4): where does the decision-relevant reliability live?

Usage:
    uv run --no-project --with numpy --with matplotlib python scripts/analyze_experiment3_trace.py \
        logs/experiment3_trace/<run>/rows.jsonl [out.png]

Normalised effect per trial = (m_clean - m_patched) / (m_clean - m_twin): the share of the
flip (original -> names-swapped history) carried by patching that region at that layer.
Trials whose twin barely differs (|m_clean - m_twin| < min_gap nats) are excluded.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict

REGIONS = ("hist_names", "hist_docs", "hist_replies", "hist_feedback", "hist_other",
           "test_names", "test_rest", "history", "all")
MIN_GAP = 1.0


def main(path, out_png=None):
    rows = [json.loads(l) for l in open(path)]
    print(f"{len(rows)} trials")
    print("prompts aligned, differing only at history names:",
          sum(r["differing_in_hist_names"] for r in rows), "/", len(rows))
    gaps = [r["margin_clean"] - r["margin_twin"] for r in rows]
    print("clean margin mean {:+.2f}, twin margin mean {:+.2f}, flip size mean {:.2f} (min {:.2f})".format(
        statistics.fmean(r["margin_clean"] for r in rows), statistics.fmean(r["margin_twin"] for r in rows),
        statistics.fmean(gaps), min(gaps)))
    keep = [r for r in rows if abs(r["margin_clean"] - r["margin_twin"]) >= MIN_GAP]
    print(f"using {len(keep)} trials with |flip| >= {MIN_GAP} nats")
    eff = defaultdict(list)
    for r in keep:
        gap = r["margin_clean"] - r["margin_twin"]
        for e in r["effects"]:
            eff[(e["layer"], e["region"])].append((r["margin_clean"] - e["margin"]) / gap)
    layers = sorted({k[0] for k in eff})
    print("\nmean normalised effect (0 = none, 1 = full flip)")
    print("layer " + " ".join(f"{r:>13}" for r in REGIONS))
    grid = []
    for layer in layers:
        vals = [statistics.fmean(eff[(layer, r)]) if eff.get((layer, r)) else float("nan") for r in REGIONS]
        grid.append(vals)
        print(f"L{layer:<4} " + " ".join(f"{v:>13.2f}" for v in vals))
    print("\nexample region tokens:", json.dumps(rows[0]["region_tokens_example"])[:600])
    if out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(grid, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(REGIONS)), REGIONS, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(layers)), [str(l) for l in layers], fontsize=8)
        ax.set_ylabel("layer patched")
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.6 else "black")
        fig.colorbar(im, label="share of the flip carried by the patch")
        ax.set_title("Gemma 4: where the reliability that drives the decision lives", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_png, dpi=200)
        print("wrote", out_png)


if __name__ == "__main__":
    main(*sys.argv[1:])
