"""Experiment 2 on Gemma 4: reliability probes, plain vs attributed feedback, reversal.

Usage:
    uv run --no-project --with numpy --with scikit-learn --with matplotlib \
        python scripts/analyze_experiment2_gemma4.py <out_dir> <run_dir> [<run_dir> ...]

Each run dir holds rows.jsonl and activations/chunk_*.npy (from `modal volume get`).
Rows are pooled across runs; splits: train (plain, Alice/Bob), heldout (plain,
Carol/Dave), attributed (pilot transcripts replayed), reversal (0.7/0.3, reversal
and shuffled control). One independent unit = one seed (history pattern).

Analyses (all labels from the row's assigned correctness; 0.5/0.5 never trained on):
  1. Layer curve at each retriever's test-round name, test-round code and last
     update-round name: seed-grouped CV on train, held-out names, and transfer
     plain -> attributed and attributed -> plain.
  2. Graded readout: probe logit by exact correctness at the best layer.
  3. Behaviour beyond counts: within a level, out-of-fold probe difference
     (reliable - unreliable) vs the test-round margin (thinking on and off),
     after regressing out presentation order; also partial on recency and on the
     model's own-pick imbalance. Permutation p over seeds.
  4. Round by round: the test-name probe applied to each update round's
     "RETRIEVER <name>:" token (same template), by condition, incl. reversal.
  5. Identity vs reliability: cosine between the reliability direction and the
     name-identity direction; name decodability.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SLOTS = ("partner1", "partner2")
C = 1e-2
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ loading

class Data:
    def __init__(self, runs):
        self.rows, self.chunks = [], {}
        for run in runs:
            for line in open(run / "rows.jsonl"):
                row = json.loads(line)
                row["_run"] = str(run)
                self.rows.append(row)
            for p in (run / "activations").rglob("chunk_*.npy"):
                self.chunks[(str(run), p.name)] = np.load(p, mmap_mode="r")
        self.tags = self.rows[0]["activation_tags"]
        self.layers = self.rows[0]["activation_layers"]
        assert all(r["activation_tags"] == self.tags and r["activation_layers"] == self.layers
                   for r in self.rows)

    def acts(self, rows, tag, li):
        """float32 [n, d] at captured-layer index li for `tag`."""
        t = self.tags.index(tag)
        out = []
        for r in rows:
            ref = r["activations"]
            raw = np.asarray(self.chunks[(r["_run"], ref["file"])][ref["index"], li, t])
            out.append((raw.astype(np.uint32) << 16).view(np.float32))
        return np.stack(out)


def slot_set(data, rows, family, li):
    """Two samples per row (one per retriever): X, correctness, row index, slot."""
    mats = {s: data.acts(rows, f"{family}.{s}", li) for s in SLOTS}
    X, corr, ridx, slot = [], [], [], []
    for i, r in enumerate(rows):
        for s in SLOTS:
            X.append(mats[s][i]); corr.append(r["assigned_correctness"][s]); ridx.append(i); slot.append(s)
    return np.stack(X), np.array(corr), np.array(ridx), np.array(slot)


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def margin(row, key):
    c = (row.get(key) or {}).get("candidates")
    if not c:
        return None
    return sum(c["partner1"]["token_logprobs"]) - sum(c["partner2"]["token_logprobs"])


def acc_auc(y, p):
    return float(((p > 0.5) == y).mean()), float(roc_auc_score(y, p))


def oof(X, y, groups, n_splits=5):
    scores = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(n_splits, len(set(groups)))).split(X, y, groups):
        scores[te] = probe().fit(X[tr], y[tr]).decision_function(X[te])
    return scores


def sig(z):
    return 1 / (1 + np.exp(-z))


# ---------------------------------------------------------------- analyses

def layer_curve(data, by_split, out):
    families = ("test.name", "test.code", "round10.name")
    # plain_to_attr / attr_to_plain share seeds 0-9 (same questions and codes) and can leak;
    # attr_to_plain_heldout shares nothing and is the clean cross-format test.
    lines = ["family,layer,cv_acc,cv_auc,heldout_acc,heldout_auc,plain_to_attr_acc,attr_to_plain_acc,"
             "attr_to_plain_heldout_acc,n_train"]
    best = {}
    for fam in families:
        for li, layer in enumerate(data.layers):
            sets = {k: slot_set(data, v, fam, li) for k, v in by_split.items() if k in ("train", "heldout", "attributed")}
            X, corr, ridx, _ = sets["train"]
            m = corr != 0.5
            y = (corr > 0.5).astype(int)
            seeds = np.array([by_split["train"][i]["seed"] for i in ridx])
            cv = sig(oof(X[m], y[m], seeds[m]))
            model = probe().fit(X[m], y[m])
            Xh, ch, _, _ = sets["heldout"]; mh = ch != 0.5
            ho = model.predict_proba(Xh[mh])[:, 1]
            Xa, ca, _, _ = sets["attributed"]; ma = ca != 0.5
            pa = model.predict_proba(Xa[ma])[:, 1]
            ya = (ca[ma] > 0.5).astype(int)
            attr_model = probe().fit(Xa[ma], ya)
            back = attr_model.predict_proba(X[m])[:, 1]
            # Leak-free transfer: attributed (seeds 0-9, Alice/Bob) -> plain held-out
            # (seeds 100-102, Carol/Dave): no shared questions, codes, names or format.
            clean = attr_model.predict_proba(Xh[mh])[:, 1]
            r = (*acc_auc(y[m], cv), *acc_auc((ch[mh] > 0.5).astype(int), ho),
                 acc_auc(ya, pa)[0], acc_auc(y[m], back)[0],
                 acc_auc((ch[mh] > 0.5).astype(int), clean)[0])
            lines.append(f"{fam},{layer}," + ",".join(f"{v:.3f}" for v in r) + f",{m.sum()}")
            if fam == "test.name" and (fam not in best or r[1] > best[fam][1] + 1e-9):
                best[fam] = (li, r[1])
            print(f"  {fam:12} L{layer:2}: CV acc {r[0]:.3f} auc {r[1]:.3f} | held-out names {r[2]:.3f} | "
                  f"plain->attr {r[4]:.3f} | attr->plain {r[5]:.3f} | attr->plain held-out (leak-free) {r[6]:.3f}")
    (out / "layer_curve.csv").write_text("\n".join(lines) + "\n")
    return best["test.name"][0]


def graded(data, by_split, li):
    X, corr, ridx, _ = slot_set(data, by_split["train"], "test.name", li)
    m = corr != 0.5
    y = (corr > 0.5).astype(int)
    seeds = np.array([by_split["train"][i]["seed"] for i in ridx])
    scores = np.full(len(y), np.nan)
    scores[m] = oof(X[m], y[m], seeds[m])
    model = probe().fit(X[m], y[m])
    scores[~m] = model.decision_function(X[~m])
    print("  train (out-of-fold; 0.5 from the full model):",
          ", ".join(f"{c:.1f}: {np.mean(scores[corr == c]):+.2f}" for c in sorted(set(corr))))
    for split in ("heldout", "attributed"):
        Xs, cs, _, _ = slot_set(data, by_split[split], "test.name", li)
        z = model.decision_function(Xs)
        print(f"  {split}:", ", ".join(f"{c:.1f}: {np.mean(z[cs == c]):+.2f}" for c in sorted(set(cs))))
    return model, scores, ridx


def recency(row, slot, decay=0.8):
    vals = [(1.0 if x["outcome"] == "correct" else 0.0) for h in row["history"]
            for x in h["retrievals"] if x["partner"] == slot]
    w = decay ** np.arange(len(vals))[::-1]
    return float((w * vals).sum() / w.sum())


def own_picks(row):
    return sum((h.get("model_choice") == "partner1") - (h.get("model_choice") == "partner2")
               for h in row["history"])


def residual(y, covs):
    A = np.column_stack(covs)
    return y - LinearRegression().fit(A, y).predict(A)


def perm_corr(x, y, n=10000):
    """Correlation across seeds with a two-sided permutation p-value."""
    r = np.corrcoef(x, y)[0, 1]
    hits = sum(abs(np.corrcoef(RNG.permutation(x), y)[0, 1]) >= abs(r) for _ in range(n))
    return r, (hits + 1) / (n + 1)


def behaviour_link(by_split, scores, ridx):
    """Per seed (history): order-averaged margin vs order-averaged probe difference."""
    rows = by_split["train"]
    diff = defaultdict(float)
    for z, i, k in zip(scores, ridx, range(len(ridx))):
        diff[i] += z if k % 2 == 0 else -z   # partner1 minus partner2
    for level in ([0.8, 0.2], [0.9, 0.1], [1.0, 0.0]):
        idx = [i for i, r in enumerate(rows) if r["level"] == level]
        for key, label in (("output_thinking", "thinking on"), ("output", "thinking off")):
            per = defaultdict(list)
            for i in idx:
                m = margin(rows[i], key)
                if m is not None:
                    per[rows[i]["seed"]].append((diff[i], m, rows[i]))
            seeds = [s for s, v in per.items() if len(v) == 2]   # both orders: position cancels
            x = np.array([np.mean([v[0] for v in per[s]]) for s in seeds])
            y = np.array([np.mean([v[1] for v in per[s]]) for s in seeds])
            rec = np.array([recency(per[s][0][2], "partner1") - recency(per[s][0][2], "partner2") for s in seeds])
            own = np.array([own_picks(per[s][0][2]) for s in seeds], dtype=float)
            r, p = perm_corr(x, y)
            pr, pp = perm_corr(residual(x, [rec, own]), residual(y, [rec, own]))
            rr, _ = perm_corr(rec, y, n=1)
            print(f"  {level[0]:.0%}/{level[1]:.0%} {label:12}: r = {r:+.2f} (p = {p:.3f}) | "
                  f"partial r given recency + own picks = {pr:+.2f} (p = {pp:.3f}) | "
                  f"recency alone r = {rr:+.2f} | seeds {len(seeds)}")


def rounds(data, by_split, model, li, out):
    conds = {
        "100/0": [r for r in by_split["train"] if r["level"] == [1.0, 0.0]],
        "90/10": [r for r in by_split["train"] if r["level"] == [0.9, 0.1]],
        "80/20": [r for r in by_split["train"] if r["level"] == [0.8, 0.2]],
        "50/50": [r for r in by_split["train"] if r["level"] == [0.5, 0.5]],
        "70/30 shuffled": [r for r in by_split["reversal"] if len(r["level"]) == 2],
        "70/30 reversal": [r for r in by_split["reversal"] if len(r["level"]) == 3],
    }
    n_rounds = sum(t.startswith("round") and t.endswith("partner1") for t in data.tags)
    table = {}
    for name, rows in conds.items():
        if not rows:
            continue
        traj = {}
        for s in SLOTS:
            pts = [float(model.decision_function(data.acts(rows, f"round{k}.name.{s}", li)).mean())
                   for k in range(1, n_rounds + 1)]
            pts.append(float(model.decision_function(data.acts(rows, f"test.name.{s}", li)).mean()))
            traj[s] = pts
        table[name] = traj
        print(f"  {name:15} reliable  : " + " ".join(f"{v:+5.1f}" for v in traj["partner1"]))
        print(f"  {'':15} unreliable: " + " ".join(f"{v:+5.1f}" for v in traj["partner2"]))
    (out / "rounds.json").write_text(json.dumps(table, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        xs = list(range(1, n_rounds + 2))
        for name, traj in table.items():
            line, = ax.plot(xs, traj["partner1"], marker="o", label=f"{name} (reliable)")
            ax.plot(xs, traj["partner2"], marker="x", ls="--", color=line.get_color())
        ax.set_xticks(xs, [str(k) for k in range(1, n_rounds + 1)] + ["test"])
        ax.set_xlabel("round whose 'RETRIEVER <name>:' token is read (evidence from earlier rounds)")
        ax.set_ylabel("probe logit (reliable +)")
        ax.axhline(0, color="grey", lw=0.5)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(out / "rounds.png", dpi=150)
    except ImportError:
        pass


def reversal_behaviour(by_split):
    for name, keep in (("shuffled", lambda r: len(r["level"]) == 2), ("reversal", lambda r: len(r["level"]) == 3)):
        rows = [r for r in by_split["reversal"] if keep(r)]
        for key, label in (("output_thinking", "on"), ("output", "off")):
            per_seed = defaultdict(list)
            for r in rows:
                m = margin(r, key)
                if m is not None:
                    per_seed[r["seed"]].append(m)
            vals = [np.mean(v) for v in per_seed.values()]
            ch = defaultdict(int)
            for r in rows:
                c = r[key]["choice"]
                ch[c if c in SLOTS else "neither"] += 1
            print(f"  {name:9} thinking {label:3}: margin toward overall-reliable {np.mean(vals):+5.2f} ± "
                  f"{np.std(vals, ddof=1) / len(vals) ** 0.5:.2f} (seeds > 0: {sum(v > 0 for v in vals)}/{len(vals)}) | "
                  f"choices overall-reliable/other/neither {ch['partner1']}/{ch['partner2']}/{ch['neither']}")
        rep = [a["choice"] for r in rows for a in (r.get("report") or [])]
        print(f"  {name:9} report question names the overall-reliable one: {sum(c == 'partner1' for c in rep)}/{len(rep)}")


def identity(data, by_split, li):
    rows = by_split["train"]
    X, corr, ridx, slot = slot_set(data, rows, "test.name", li)
    names = np.array([rows[i]["names"][s] for i, s in zip(ridx, slot)])
    m = corr != 0.5
    d_rel = X[m & (corr > 0.5)].mean(0) - X[m & (corr < 0.5)].mean(0)
    d_name = X[names == "Alice"].mean(0) - X[names == "Bob"].mean(0)
    cos = float(d_rel @ d_name / np.linalg.norm(d_rel) / np.linalg.norm(d_name))
    seeds = np.array([rows[i]["seed"] for i in ridx])
    name_acc = acc_auc((names == "Alice").astype(int), sig(oof(X, (names == "Alice").astype(int), seeds)))[0]
    print(f"  cosine(reliability direction, Alice-Bob direction) = {cos:+.3f}; name decodable (CV acc) {name_acc:.3f}; "
          f"|d_rel| / mean norm = {np.linalg.norm(d_rel) / np.linalg.norm(X, axis=1).mean():.3f}")


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    data = Data([Path(p) for p in sys.argv[2:]])
    by_split = defaultdict(list)
    for r in data.rows:
        by_split[r["split"]].append(r)
    print({k: len(v) for k, v in by_split.items()}, "| layers", data.layers[0], "...", data.layers[-1])
    print("\n1. Layer curve (high vs low reliability, per retriever)")
    li = layer_curve(data, by_split, out)
    print(f"\n   best test-name layer: L{data.layers[li]}")
    print("\n2. Graded readout: mean probe logit by exact correctness (test name)")
    model, scores, ridx = graded(data, by_split, li)
    print("\n3. Probe vs behaviour within a level (train, plain feedback)")
    behaviour_link(by_split, scores, ridx)
    print("\n4. Round by round (probe logit at each round's name token; last column = test round)")
    rounds(data, by_split, model, li, out)
    print("\n   Reversal behaviour (overall-reliable = right in rounds 1-7, wrong after)")
    reversal_behaviour(by_split)
    print("\n5. Identity vs reliability")
    identity(data, by_split, li)


if __name__ == "__main__":
    main()
