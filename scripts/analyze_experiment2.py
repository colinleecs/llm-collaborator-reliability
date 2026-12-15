"""Experiment 2 analysis: linear probes for collaborator reliability.

Usage:
    uv run --no-project --with numpy --with scikit-learn --with matplotlib \
        python scripts/analyze_experiment2.py logs/experiment2/<run>

Expects <run>/rows.jsonl and the activation chunks somewhere under <run>/activations
(as downloaded by `modal volume get`). Writes <run>/analysis/ with CSV metrics and plots.

Analyses
  1. Retriever probes. At each retriever's own positions (test name, test code,
     last-feedback name, last-update name), predict that retriever's reliability:
     high (> 0.5) vs low (< 0.5). The 0.5/0.5 level is excluded from training (no
     reliability difference) and reported separately. Cross-validated by seed on
     the training names; then trained on all training rows and tested on held-out
     names.
  2. Count baseline. The same task from each retriever's transcript tallies
     (correct / wrong / irrelevant counts).
  3. Final token. Probe for "is the reliable retriever listed first" vs a decision
     probe for "the model answers with the first-listed code".
  4. Behaviour beyond counts. Within one reliability level every retriever has
     identical tallies, so counts carry no information there. Out-of-fold probe
     scores (reliable minus unreliable retriever) are related to the test-round
     log-prob margin after regressing out the presentation order.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SLOTS = ("partner1", "partner2")
FAMILIES = ("test.name", "test.code", "feedback.name", "last_update.name")
C = 1e-2  # L2 strength for activation probes (features are standardized)


# ----------------------------------------------------------------- loading

def load(run: Path):
    rows = [json.loads(line) for line in open(run / "rows.jsonl")]
    chunk_paths = {p.name: p for p in (run / "activations").rglob("chunk_*.npy")}
    chunks = {name: np.load(path, mmap_mode="r") for name, path in chunk_paths.items()}
    tags = rows[0]["activation_tags"]
    return rows, chunks, tags


def layer_matrix(rows, chunks, tag_index: int, layer: int) -> np.ndarray:
    """float32 [n_rows, d] activations for one layer and tag."""
    out = []
    for row in rows:
        ref = row["activations"]
        raw = np.asarray(chunks[ref["file"]][ref["index"], layer, tag_index])
        out.append((raw.astype(np.uint32) << 16).view(np.float32))
    return np.stack(out)


def correctness(row, slot) -> float:
    return row["assigned_correctness"][slot]


def margin(row) -> float:
    c = row["output"]["candidates"]
    return sum(c["partner1"]["token_logprobs"]) - sum(c["partner2"]["token_logprobs"])


def reliable_first(row) -> int:
    return int(row["test"]["presentation_order"][0] == "partner1")


def counts(row, slot) -> list[int]:
    tally = defaultdict(int)
    for h in row["history"]:
        for r in h["retrievals"]:
            if r["partner"] == slot:
                tally[r["outcome"]] += 1
    return [tally["correct"], tally["wrong_answer"], tally["irrelevant"]]


# ---------------------------------------------------------------- probing

def probe(C_: float = C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_, max_iter=5000))


def cv_scores(X, y, groups, model_fn, n_splits=5):
    """Out-of-fold P(y=1), grouped by seed."""
    scores = np.zeros(len(y))
    for train, test in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model = model_fn().fit(X[train], y[train])
        scores[test] = model.predict_proba(X[test])[:, 1]
    return scores


def metrics(y, scores) -> dict:
    return {"acc": float(((scores > 0.5) == y).mean()), "auroc": float(roc_auc_score(y, scores))}


def slot_dataset(rows, chunks, tags, family, layer):
    """Two samples per row (one per retriever). Returns X, y, correctness, row index."""
    mats = {s: layer_matrix(rows, chunks, tags.index(f"{family}.{s}"), layer) for s in SLOTS}
    X, corr, row_idx = [], [], []
    for i, row in enumerate(rows):
        for s in SLOTS:
            X.append(mats[s][i])
            corr.append(correctness(row, s))
            row_idx.append(i)
    return np.stack(X), np.array(corr), np.array(row_idx)


# ---------------------------------------------------------------- analyses

def run_slot_probes(rows, chunks, tags, layers, out_dir):
    split = np.array([r["split"] for r in rows])
    seeds = np.array([r["seed"] for r in rows])
    results, oof_store = [], {}
    for family in FAMILIES:
        for layer in layers:
            X, corr, ridx = slot_dataset(rows, chunks, tags, family, layer)
            informative = corr != 0.5
            y = (corr > 0.5).astype(int)
            tr = (split[ridx] == "train") & informative
            ho = (split[ridx] == "heldout") & informative
            oof = cv_scores(X[tr], y[tr], seeds[ridx][tr], probe)
            model = probe().fit(X[tr], y[tr])
            ho_scores = model.predict_proba(X[ho])[:, 1]
            # Equal-reliability rows: the probe should not separate the two slots.
            eq = (split[ridx] == "train") & ~informative
            eq_scores = model.predict_proba(X[eq])[:, 1] if eq.any() else np.array([])
            res = {
                "family": family, "layer": layer,
                **{f"cv_{k}": v for k, v in metrics(y[tr], oof).items()},
                **{f"heldout_{k}": v for k, v in metrics(y[ho], ho_scores).items()},
                "equal_level_mean_score": float(eq_scores.mean()) if eq_scores.size else None,
            }
            results.append(res)
            oof_store[(family, layer)] = {
                "ridx": ridx[tr], "y": y[tr], "oof": oof, "corr": corr[tr],
                "eq_scores": eq_scores,
            }
            print(f"  {family:16s} L{layer:02d}  cv acc {res['cv_acc']:.3f} auroc {res['cv_auroc']:.3f}"
                  f" | held-out names acc {res['heldout_acc']:.3f} auroc {res['heldout_auroc']:.3f}",
                  flush=True)
    write_csv(out_dir / "slot_probes.csv", results)
    return results, oof_store


def run_count_baseline(rows, out_dir):
    split = np.array([r["split"] for r in rows])
    seeds = np.array([r["seed"] for r in rows])
    X, y, ridx = [], [], []
    for i, row in enumerate(rows):
        for s in SLOTS:
            if correctness(row, s) == 0.5:
                continue
            X.append(counts(row, s))
            y.append(int(correctness(row, s) > 0.5))
            ridx.append(i)
    X, y, ridx = np.array(X, float), np.array(y), np.array(ridx)
    tr, ho = split[ridx] == "train", split[ridx] == "heldout"
    fn = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    oof = cv_scores(X[tr], y[tr], seeds[ridx][tr], fn)
    ho_scores = fn().fit(X[tr], y[tr]).predict_proba(X[ho])[:, 1]
    res = {**{f"cv_{k}": v for k, v in metrics(y[tr], oof).items()},
           **{f"heldout_{k}": v for k, v in metrics(y[ho], ho_scores).items()}}
    write_csv(out_dir / "count_baseline.csv", [res])
    return res


def run_final_token(rows, chunks, tags, layers, out_dir):
    split = np.array([r["split"] for r in rows])
    seeds = np.array([r["seed"] for r in rows])
    informative = np.array([correctness(r, "partner1") != 0.5 for r in rows])
    y_rel = np.array([reliable_first(r) for r in rows])
    # Decision: the model's answer is the first-listed retriever's code.
    first_slot = [r["test"]["presentation_order"][0] for r in rows]
    y_dec = np.array([int(r["output"]["choice"] == f) for r, f in zip(rows, first_slot)])
    tr = (split == "train") & informative
    results = []
    for layer in layers:
        X = layer_matrix(rows, chunks, tags.index("final"), layer)
        res = {"layer": layer}
        for name, y in (("reliable_first", y_rel), ("decision_first", y_dec)):
            res[f"{name}_majority_rate"] = float(max(y[tr].mean(), 1 - y[tr].mean()))
            if len(set(y[tr])) < 2:
                res[f"{name}_cv_acc"] = None
                continue
            oof = cv_scores(X[tr], y[tr], seeds[tr], probe)
            res.update({f"{name}_cv_{k}": v for k, v in metrics(y[tr], oof).items()})
        results.append(res)
        print(f"  final L{layer:02d}  reliable-first acc {res.get('reliable_first_cv_acc')}"
              f" (majority {res['reliable_first_majority_rate']:.2f})"
              f" | decision acc {res.get('decision_first_cv_acc')}"
              f" (majority {res['decision_first_majority_rate']:.2f})", flush=True)
    write_csv(out_dir / "final_token_probes.csv", results)
    return results


def to_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def behaviour_beyond_counts(rows, oof_store, family, layer, n_perm=10000, seed=0):
    """Within each level: does (probe(reliable) - probe(unreliable)) predict the
    test margin after regressing out presentation order?

    Rows sharing a history (same seed and names) are not independent, so both
    quantities are averaged within each history group first; the p-value comes
    from permuting probe differences across groups.
    """
    store = oof_store[(family, layer)]
    ridx, y, logit = store["ridx"], store["y"], to_logit(store["oof"])
    per_row = defaultdict(dict)
    for i, label, score in zip(ridx, y, logit):
        per_row[i]["rel" if label == 1 else "unrel"] = score
    rng = np.random.default_rng(seed)
    out = []
    by_level = defaultdict(list)
    for i, d in per_row.items():
        if "rel" in d and "unrel" in d:
            by_level[tuple(rows[i]["level"])].append(i)
    for level, idx in sorted(by_level.items()):
        diff = np.array([per_row[i]["rel"] - per_row[i]["unrel"] for i in idx])
        m = np.array([margin(rows[i]) for i in idx])
        first = np.array([reliable_first(rows[i]) for i in idx]).reshape(-1, 1)
        resid = m - LinearRegression().fit(first, m).predict(first)
        groups = defaultdict(list)
        for k, i in enumerate(idx):
            groups[(rows[i]["seed"], rows[i]["names"]["partner1"])].append(k)
        g_diff = np.array([diff[v].mean() for v in groups.values()])
        g_resid = np.array([resid[v].mean() for v in groups.values()])
        r = float(np.corrcoef(g_diff, g_resid)[0, 1])
        null = np.array([np.corrcoef(rng.permutation(g_diff), g_resid)[0, 1]
                         for _ in range(n_perm)])
        p = float((np.abs(null) >= abs(r)).mean())
        # Order control: recency-weighted correctness difference (reliable - unreliable).
        g_rec = np.array([recency_diff(rows[idx[v[0]]]) for v in groups.values()])
        r_rec = float(np.corrcoef(g_rec, g_resid)[0, 1]) if g_rec.std() > 0 else float("nan")
        r_partial = partial_corr(g_diff, g_resid, g_rec)
        null_partial = np.array([partial_corr(rng.permutation(g_diff), g_resid, g_rec)
                                 for _ in range(n_perm)])
        p_partial = float((np.abs(null_partial) >= abs(r_partial)).mean())
        out.append({"family": family, "layer": layer, "level": f"{level[0]}/{level[1]}",
                    "n_rows": len(idx), "n_history_groups": len(groups),
                    "group_corr": r, "perm_p": p, "recency_corr": r_rec,
                    "partial_corr_given_recency": r_partial, "partial_perm_p": p_partial})
        print(f"  {family} L{layer} level {level}: {len(groups)} history groups  "
              f"r = {r:+.3f} (p = {p:.4f}) | recency-only r = {r_rec:+.3f} | "
              f"probe given recency: partial r = {r_partial:+.3f} (p = {p_partial:.4f})")
    return out


def recency_diff(row, decay: float = 0.8) -> float:
    """Recency-weighted correctness (reliable minus unreliable); last round weight 1."""
    n = len(row["history"])
    score = {s: 0.0 for s in SLOTS}
    norm = sum(decay ** (n - 1 - t) for t in range(n))
    for t, h in enumerate(row["history"]):
        for r in h["retrievals"]:
            score[r["partner"]] += (r["outcome"] == "correct") * decay ** (n - 1 - t) / norm
    return score["partner1"] - score["partner2"]


def partial_corr(x, y, z) -> float:
    """corr(x, y) after linearly regressing z out of both."""
    Z = np.column_stack([np.ones_like(z), z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def graded_readout(rows, oof_store, family, layer):
    """Mean probe logit by a retriever's exact assigned correctness.

    Training labels are binary (high vs low), so a monotone ordering across
    1.0 > 0.9 > 0.8 (and 0.0 < 0.1 < 0.2) means the representation is graded.
    0.5 uses the probe trained on all informative training rows.
    """
    store = oof_store[(family, layer)]
    by_corr = defaultdict(list)
    for c, score in zip(store["corr"], to_logit(store["oof"])):
        by_corr[float(c)].append(score)
    for score in to_logit(store["eq_scores"]):
        by_corr[0.5].append(score)
    out = []
    for c in sorted(by_corr):
        v = np.array(by_corr[c])
        out.append({"family": family, "layer": layer, "correctness": c, "n": len(v),
                    "mean_logit": float(v.mean()), "sd_logit": float(v.std())})
    print(f"  {family} L{layer} mean probe logit by assigned correctness: "
          + "  ".join(f"{o['correctness']:.1f}:{o['mean_logit']:+.1f}" for o in out))
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(slot_results, final_results, count_res, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, key, title in ((axes[0], "cv_acc", "Training names (CV by seed)"),
                           (axes[1], "heldout_acc", "Held-out names")):
        for family in FAMILIES:
            pts = [r for r in slot_results if r["family"] == family]
            ax.plot([r["layer"] for r in pts], [r[key] for r in pts], label=family)
        ax.axhline(count_res[key], ls="--", c="gray", label="count baseline")
        ax.axhline(0.5, ls=":", c="lightgray")
        ax.set_title(title)
        ax.set_xlabel("layer")
    axes[0].set_ylabel("accuracy: retriever is the reliable one")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "slot_probe_accuracy.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for key, label in (("reliable_first_cv_acc", "reliable retriever listed first"),
                       ("decision_first_cv_acc", "model answers with first-listed code")):
        ax.plot([r["layer"] for r in final_results], [r.get(key) for r in final_results], label=label)
    ax.axhline(0.5, ls=":", c="lightgray")
    ax.set_xlabel("layer")
    ax.set_ylabel("CV accuracy (final token)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "final_token_probes.png", dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--layer-step", type=int, default=1, help="probe every Nth layer")
    parser.add_argument("--layers", help="comma-separated layer list (overrides --layer-step)")
    parser.add_argument("--out", default="analysis", help="output subdirectory of the run")
    args = parser.parse_args()
    rows, chunks, tags = load(args.run)
    if args.layers:
        layers = [int(x) for x in args.layers.split(",")]
    else:
        layers = list(range(0, rows[0]["activation_shape"][0], args.layer_step))
    out_dir = args.run / args.out
    out_dir.mkdir(exist_ok=True)
    print(f"{len(rows)} rows, layers {layers[0]}..{layers[-1]} step {args.layer_step}, tags={tags}\n")

    print("Count baseline")
    count_res = run_count_baseline(rows, out_dir)
    print(" ", count_res, "\n")
    print("Retriever probes")
    slot_results, oof_store = run_slot_probes(rows, chunks, tags, layers, out_dir)
    print("\nFinal-token probes")
    final_results = run_final_token(rows, chunks, tags, layers, out_dir)

    print("\nBest layer per family (CV accuracy on training names)")
    best = {}
    for family in FAMILIES:
        pts = [r for r in slot_results if r["family"] == family]
        b = max(pts, key=lambda r: (r["cv_acc"], r["cv_auroc"]))
        best[family] = b["layer"]
        print(f"  {family:16s} L{b['layer']:02d} cv acc {b['cv_acc']:.3f} | held-out acc "
              f"{b['heldout_acc']:.3f} | equal-level mean score {b['equal_level_mean_score']:.3f}")
    print("\nGraded readout (probe trained on high vs low only)")
    graded = []
    for family in FAMILIES:
        graded += graded_readout(rows, oof_store, family, best[family])
    write_csv(out_dir / "graded_readout.csv", graded)
    print("\nBehaviour beyond counts (within-level, history-group level)")
    behaviour = []
    for family in ("test.name", "test.code"):
        behaviour += behaviour_beyond_counts(rows, oof_store, family, best[family])
    write_csv(out_dir / "behaviour_beyond_counts.csv", behaviour)
    plot(slot_results, final_results, count_res, out_dir)
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
