"""Experiment 3 analysis: effect of reliability steering on reliance.

Usage:
    uv run --no-project --with matplotlib python scripts/analyze_experiment3.py logs/experiment3/<run>

Definitions (derived from raw rows):
    margin        log p(reliable retriever's code) - log p(unreliable retriever's code)
    delta         margin(steered) - margin(no intervention), same trial
    report margin log p(reliable name) - log p(unreliable name), averaged over both
                  name orders in the "which retriever has been more reliable" question
Deltas are averaged within history groups (seed x name assignment) before
computing mean ± SE and sign tests, because trials in a group share a history.
Writes <run>/analysis/conditions.csv and dose_response.png.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def margin(candidates: dict) -> float:
    return (sum(candidates["partner1"]["token_logprobs"])
            - sum(candidates["partner2"]["token_logprobs"]))


def report_margin(row: dict) -> float | None:
    if not row["report"]:
        return None
    return statistics.fmean(margin(a["candidates"]) for a in row["report"])


def group_key(row: dict):
    return (row["split"], row["seed"], row["names"]["partner1"])


def sign_p(pos: int, neg: int) -> float:
    n = pos + neg
    if n == 0:
        return float("nan")
    k = min(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def clustered(deltas_by_group: dict) -> dict:
    means = [statistics.fmean(v) for v in deltas_by_group.values()]
    m = statistics.fmean(means)
    se = statistics.stdev(means) / math.sqrt(len(means)) if len(means) > 1 else float("nan")
    pos, neg = sum(x > 0 for x in means), sum(x < 0 for x in means)
    return {"mean": m, "se": se, "groups": len(means), "pos": pos, "neg": neg, "p": sign_p(pos, neg)}


def summarize(rows: list[dict], split: str | None = None) -> list[dict]:
    if split:
        rows = [r for r in rows if r["split"] == split]
    base = {r["source_trial_id"]: r for r in rows if r["condition"]["id"] == "none"}
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]["id"]].append(r)
    out = []
    for cid, rs in by_cond.items():
        c = rs[0]["condition"]
        counts = {}
        for first in ("partner1", "partner2"):
            sub = [r for r in rs if r["test"]["presentation_order"][0] == first]
            ch = Counter(r["output"]["choice"] for r in sub)
            role = "reliable_first" if first == "partner1" else "reliable_second"
            counts[f"{role}_n"] = len(sub)
            counts[f"{role}_follows_reliable"] = ch["partner1"]
            counts[f"{role}_follows_unreliable"] = ch["partner2"]
        d_test, d_rep = defaultdict(list), defaultdict(list)
        rep_correct = rep_total = 0
        for r in rs:
            b = base[r["source_trial_id"]]
            d_test[group_key(r)].append(margin(r["output"]["candidates"])
                                        - margin(b["output"]["candidates"]))
            if r["report"] and b["report"]:
                d_rep[group_key(r)].append(report_margin(r) - report_margin(b))
                rep_correct += sum(a["choice"] == "partner1" for a in r["report"])
                rep_total += len(r["report"])
        t = clustered(d_test)
        rec = {"condition": cid, "kind": c["kind"], "layer": c.get("layer"), "site": c.get("site"),
               "mode": c.get("mode"), "strength": c.get("strength"), "random_seed": c.get("random_seed"),
               "n_trials": len(rs), **counts,
               "delta_margin": t["mean"], "delta_margin_se": t["se"], "groups": t["groups"],
               "groups_pos": t["pos"], "groups_neg": t["neg"], "sign_p": t["p"]}
        if d_rep:
            rp = clustered(d_rep)
            rec.update({"report_names_reliable": rep_correct, "report_total": rep_total,
                        "delta_report_margin": rp["mean"], "delta_report_margin_se": rp["se"]})
        out.append(rec)
    order = {"none": 0, "reliability": 1, "random": 2}
    out.sort(key=lambda r: (order[r["kind"]], r["layer"] or 0, r["site"] or "", r["mode"] or "",
                            r["strength"] or 0, r["random_seed"] or 0))
    return out


def print_table(summary: list[dict], title: str) -> None:
    print(f"\n{title}")
    print(f"{'condition':46s} | rel 2nd: follows rel | rel 1st: follows rel | "
          f"Δmargin (nats, groups)      | report: names rel, Δmargin")
    for r in summary:
        rep = ""
        if "report_total" in r:
            rep = (f"{r['report_names_reliable']:>3}/{r['report_total']:<3} "
                   f"{r['delta_report_margin']:+6.2f} ± {r['delta_report_margin_se']:.2f}")
        print(f"{r['condition']:46s} | {r['reliable_second_follows_reliable']:>3}/{r['reliable_second_n']:<3}"
              f"              | {r['reliable_first_follows_reliable']:>3}/{r['reliable_first_n']:<3}"
              f"              | {r['delta_margin']:+6.2f} ± {r['delta_margin_se']:.2f} "
              f"({r['groups_pos']:>2}+/{r['groups_neg']:<2}-) | {rep}")


def plot(summary: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, site in zip(axes, ("test_name", "all_names")):
        for kind, mode, style in (("reliability", "lower_reliable", "-o"),
                                  ("reliability", "raise_unreliable", "-s"),
                                  ("reliability", "swap", "-^"),
                                  ("random", "swap", "--x")):
            pts = defaultdict(list)
            for r in summary:
                if r["kind"] == kind and r["site"] == site and r["mode"] == mode and r["layer"] == 17:
                    pts[r["strength"]].append(r["delta_margin"])
            if not pts:
                continue
            xs = sorted(pts)
            label = f"{mode} ({'random dir' if kind == 'random' else 'reliability dir'})"
            ax.plot(xs, [statistics.fmean(pts[x]) for x in xs], style, label=label)
        ax.axhline(0, c="lightgray", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("steering strength (× reliable–unreliable gap)")
        ax.set_title(f"layer 17, site = {site}")
    axes[0].set_ylabel("Δ margin toward reliable retriever (nats)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in open(args.run / "rows.jsonl")]
    out_dir = args.run / "analysis"
    out_dir.mkdir(exist_ok=True)

    base = [r for r in rows if r["condition"]["id"] == "none"]
    same = sum(abs(margin(r["output"]["candidates"]) - margin(r["source_output"]["candidates"])) < 1e-3
               for r in base)
    print(f"{len(rows)} rows; baseline reproduces Experiment 2 margins in {same}/{len(base)} trials")

    summary = summarize(rows)
    print_table(summary, "All trials")
    with open(out_dir / "conditions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in summary for k in r}))
        w.writeheader()
        w.writerows(summary)
    for split in ("train", "heldout"):
        sub = [r for r in summarize(rows, split)
               if r["kind"] == "none" or (r["layer"] == 17 and r["mode"] == "swap")]
        print_table(sub, f"{split} names only (layer 17 swap + random)")
    plot(summary, out_dir / "dose_response.png")
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
