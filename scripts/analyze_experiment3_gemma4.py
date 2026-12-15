"""Experiment 3 on Gemma 4: steering results per condition.

Usage:
    python scripts/analyze_experiment3_gemma4.py logs/experiment3/<run>/rows.jsonl [more rows.jsonl ...]

Per condition (paired with the unsteered "none" row of the same trial; one unit =
one history = seed x split, averaged over its two presentation orders):
    Δ margin       change in log p(reliable code) - log p(unreliable code), nats
    histories < 0  histories whose margin moved toward the unreliable retriever
    reliable 2nd   choices when the reliable retriever is listed second
                   (reliable / unreliable / neither), the position-vs-reliability conflict
    reliable 1st   same when it is listed first
Rows without scores (thinking that did not finish) are dropped from the margin.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict


def margin(out):
    c = out.get("candidates")
    if not c:
        return None
    return sum(c["partner1"]["token_logprobs"]) - sum(c["partner2"]["token_logprobs"])


def main(paths):
    rows = [json.loads(l) for p in paths for l in open(p)]
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]["id"]].append(r)
    base = {r["source_trial_id"]: margin(r["output"]) for r in by_cond["none"]}
    thinking = rows[0]["output"].get("thinking")
    print(f"{len(rows)} rows, {len(by_cond)} conditions, thinking {'on' if thinking else 'off'}\n")
    for split in ("all", "train", "heldout"):
        print(f"== {split}")
        print(f"{'condition':44} {'Δ margin':>15} {'hist<0':>7} | {'reliable 2nd: rel/unrel/neither':>31} | "
              f"{'reliable 1st: rel/unrel/neither':>31}")
        for cid, rs in by_cond.items():
            rs = [r for r in rs if split == "all" or r["split"] == split]
            if not rs:
                continue
            per_hist = defaultdict(list)
            for r in rs:
                m, b = margin(r["output"]), base.get(r["source_trial_id"])
                if m is not None and b is not None:
                    per_hist[(r["split"], r["seed"])].append(m - b)
            deltas = [statistics.fmean(v) for v in per_hist.values()]
            mean = statistics.fmean(deltas) if deltas else float("nan")
            se = statistics.stdev(deltas) / len(deltas) ** 0.5 if len(deltas) > 1 else float("nan")
            neg = sum(d < 0 for d in deltas)

            def tally(first):
                sub = [r for r in rs if (r["test"]["presentation_order"][0] == "partner1") == first]
                c = [r["output"]["choice"] for r in sub]
                return (f"{sum(x == 'partner1' for x in c):>2}/{sum(x == 'partner2' for x in c):>2}/"
                        f"{sum(x not in ('partner1', 'partner2') for x in c):>2} (n={len(sub)})")
            print(f"{cid:44} {mean:+7.2f} ± {se:4.2f} {neg:>3}/{len(deltas):<3} | {tally(False):>31} | {tally(True):>31}")
        print()
    if thinking:
        unfinished = sum(not r["output"].get("thought_closed") for r in rows)
        lengths = [r["output"].get("thinking_token_count") or 0 for r in rows]
        print(f"thinking: median {statistics.median(lengths):.0f} tokens, {unfinished} unfinished")
    print("hook applied on every steered row:",
          all(r["output"]["hook_applications"] > 0 for r in rows if r["condition"]["kind"] != "none"),
          "| steered tokens (example):", next(r["output"]["steered_tokens"] for r in rows if r["condition"]["kind"] != "none"))


if __name__ == "__main__":
    main(sys.argv[1:])
