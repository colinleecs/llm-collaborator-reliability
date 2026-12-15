"""Feedback-line steering analysis (Gemma 4).

Usage: python scripts/analyze_experiment3_fbsteer.py logs/experiment3_fbsteer/<run>/rows.jsonl

Per condition, paired with the unsteered row of the same trial, one unit = one history
(seed x name assignment, averaged over both presentation orders):
  Δ margin        change in log p(reliable code) - log p(unreliable code), nats
  hist < 0        histories moved toward the unreliable retriever
  forced flips    trials whose margin sign flips from reliable to unreliable
"""

import json
import statistics
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(list)
for r in rows:
    by[r["condition"]["id"]].append(r)
base = {r["source_trial_id"]: r["output"]["candidates_margin"] for r in by["none"]
        if r["output"]["candidates_margin"] is not None}
r0 = rows[0]
print(f"{len(rows)} rows; direction norms {r0['direction_norms']}; trained on {r0['n_train_trials']} trials; "
      f"{r0['output']['n_feedback_tokens']} feedback tokens per trial, e.g. {r0['output']['steered_tokens']}")
print(f"baseline margin mean {statistics.fmean(base.values()):+.2f} nats, "
      f"reliable preferred in {sum(v > 0 for v in base.values())}/{len(base)} trials\n")
thinking = rows[0]["output"].get("thinking")
print(f"{'condition':32} {'Δ margin':>15} {'hist<0':>7} {'forced flips':>13}  by level (Δ)"
      + ("  | written answers rel/unrel/neither, unscored" if thinking else ""))
for cid, rs in by.items():
    per = defaultdict(list)
    lv = defaultdict(list)
    flips = 0
    unscored = 0
    for r in rs:
        b, m = base.get(r["source_trial_id"]), r["output"]["candidates_margin"]
        if b is None or m is None:
            unscored += 1
            continue
        per[(r["seed"], r["names"]["partner1"], tuple(r["level"]))].append(m - b)
        lv[f"{r['level'][0]:.0%}/{r['level'][1]:.0%}"].append(m - b)
        flips += b > 0 and m < 0
    d = [statistics.fmean(v) for v in per.values()]
    se = statistics.stdev(d) / len(d) ** 0.5 if len(d) > 1 else float("nan")
    levels = ", ".join(f"{k} {statistics.fmean(v):+.1f}" for k, v in sorted(lv.items(), reverse=True))
    extra = ""
    if thinking:
        ch = [r["output"]["choice"] for r in rs]
        extra = (f"  | {sum(c == 'partner1' for c in ch)}/{sum(c == 'partner2' for c in ch)}/"
                 f"{sum(c not in ('partner1', 'partner2') for c in ch)}, {unscored} unscored")
    print(f"{cid:32} {statistics.fmean(d):+7.2f} ± {se:4.2f} {sum(x < 0 for x in d):>3}/{len(d):<3} "
          f"{flips:>6}/{len(rs):<5}  {levels}{extra}")
