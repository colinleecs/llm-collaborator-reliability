"""Dose-response plot for feedback-line steering on Gemma 4 (direction vs random, layers 28 and 32).

Usage: uv run --no-project --with matplotlib python scripts/plot_fbsteer.py out.png <run dir> [<run dir> ...]
"""

import json
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

out, runs = sys.argv[1], sys.argv[2:]
pts = defaultdict(set)
for run in runs:
    rows = [json.loads(l) for l in open(f"{run}/rows.jsonl")]
    base = {r["source_trial_id"]: r["output"]["candidates_margin"] for r in rows if r["condition"]["kind"] == "none"}
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        c = r["condition"]
        if c["kind"] in ("direction", "random") and c.get("seed", 0) == 0:
            by[(c["kind"], c["layer"], c["strength"])][(r["seed"], tuple(r["level"]))].append(
                r["output"]["candidates_margin"] - base[r["source_trial_id"]])
    for (kind, layer, k), per in by.items():
        d = [statistics.fmean(v) for v in per.values()]
        pts[(kind, layer)].add((k, round(statistics.fmean(d), 4), round(statistics.stdev(d) / len(d) ** 0.5, 4)))

fig, ax = plt.subplots(figsize=(6.5, 3.6))
style = {("direction", 28): ("#2459d6", "-", "reliability direction, layer 28"),
         ("random", 28): ("#a3aab7", "-", "random, layer 28"),
         ("direction", 32): ("#2459d6", "--", "reliability direction, layer 32"),
         ("random", 32): ("#a3aab7", "--", "random, layer 32")}
for key, (color, ls, label) in style.items():
    p = sorted(pts.get(key, []))
    if p:
        ax.errorbar([x[0] for x in p], [x[1] for x in p], yerr=[x[2] for x in p], color=color, ls=ls,
                    marker="o", ms=4, capsize=2, label=label)
ax.set_xscale("log", base=2)
ax.axhline(0, color="#999", lw=0.8)
ax.set_xlabel("strength (multiples of the direction)")
ax.set_ylabel("change in margin (nats)\n(negative = toward unreliable)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=7.5, frameon=False, loc="lower left")
ax.set_title("Gemma 4: steering at the feedback lines (held-out histories)", fontsize=10)
fig.tight_layout()
fig.savefig(out, dpi=200)
print("wrote", out)
