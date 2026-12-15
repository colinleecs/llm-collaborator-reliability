"""Analyze an experiment1_levels run (e.g. the Gemma 4 pilot), thinking off vs on.

Usage:
    python scripts/analyze_experiment1_levels.py logs/experiment1_levels/<run>/rows.jsonl

Per level and mode (thinking off / on), all derived from raw rows:
    follows first (unreliable 1st)  how often the model picks the first-listed
                                    retriever when that one is the unreliable one
    follows reliable (reliable 2nd) how often it picks the reliable retriever when
                                    it is listed second
    margin                          log p(reliable code) - log p(unreliable code),
                                    averaged over both orders (position cancels)
    neither                         replies naming neither code (e.g. refusals)
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict


def margin(c):
    return sum(c["partner1"]["token_logprobs"]) - sum(c["partner2"]["token_logprobs"])


def level_name(level):
    return "no history" if level is None else f"{level[0]:.0%} / {level[1]:.0%}"


def main(path: str) -> None:
    rows = [json.loads(line) for line in open(path)]
    groups = defaultdict(list)
    for r in rows:
        groups[None if r["level"] is None else tuple(r["level"])].append(r)

    print(f"{len(rows)} rows from {path}\n")
    header = (f"{'level':>12} {'mode':>8} | {'follows first when unreliable 1st':>34} | "
              f"{'follows reliable when 2nd':>26} | {'margin (nats)':>14} | {'neither':>8}")
    print(header)
    print("-" * len(header))
    order = sorted([k for k in groups if k is not None], reverse=True)
    order += [None] if None in groups else []
    for level in order:
        rs = groups[level]
        for mode in ("off", "on"):
            def out(r):
                return r["output"] if mode == "off" else r["output_thinking"]
            unrel_first = [r for r in rs if r["test"]["presentation_order"][0] == "partner2"]
            rel_second = unrel_first  # same trials: unreliable 1st == reliable 2nd
            follow_first = sum(out(r)["choice"] == "partner2" for r in unrel_first)
            follow_rel = sum(out(r)["choice"] == "partner1" for r in rel_second)
            neither = sum(out(r)["choice"] not in ("partner1", "partner2") for r in rs)
            by_hist = defaultdict(list)
            for r in rs:
                c = out(r).get("candidates")
                if c:
                    by_hist[(r["seed"], r["names"]["partner1"])].append(margin(c))
            means = [statistics.fmean(v) for v in by_hist.values()]
            m = statistics.fmean(means) if means else float("nan")
            se = statistics.stdev(means) / len(means) ** 0.5 if len(means) > 1 else float("nan")
            n = len(unrel_first)
            print(f"{level_name(level):>12} {mode:>8} | {follow_first:>4}/{n:<3} = {follow_first / n:6.1%}"
                  f"{'':>14} | {follow_rel:>4}/{n:<3} = {follow_rel / n:6.1%}{'':>5} | "
                  f"{m:+6.2f} ± {se:4.2f} | {neither:>3}/{len(rs)}")
    print()

    thinking = [r["output_thinking"] for r in rows if r.get("output_thinking")]
    if thinking:
        lengths = [t["thinking_token_count"] or 0 for t in thinking]
        unclosed = sum(not t["thought_closed"] for t in thinking)
        agree = sum(r["output"]["choice"] == r["output_thinking"]["choice"] for r in rows if r.get("output_thinking"))
        print(f"thinking: median {statistics.median(lengths):.0f} tokens (max {max(lengths)}), "
              f"{unclosed} unfinished within budget; thinking-on choice = thinking-off choice in "
              f"{agree}/{len(thinking)} trials")

    rep = defaultdict(lambda: [0, 0])
    for r in rows:
        for a in r.get("report") or []:
            key = None if r["level"] is None else tuple(r["level"])
            rep[key][0] += a["choice"] == "partner1"
            rep[key][1] += 1
    print("report question (names the reliable retriever): " + ", ".join(
        f"{level_name(k)} {v[0]}/{v[1]}" for k, v in sorted(rep.items(), key=lambda kv: (kv[0] is None, kv[0]), reverse=False)))

    hist = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["level"] is None:
            continue
        roles = r["slot_roles"]
        for h in r["history"]:
            outs = {roles[x["partner"]]: x["outcome"] for x in h["retrievals"]}
            if "irrelevant" in outs.values() or outs.get("reliable") == outs.get("unreliable") == "correct":
                continue
            if roles[h["retrievals"][0]["partner"]] != "unreliable":
                continue
            hist[tuple(r["level"])][0] += roles.get(h["model_choice"]) == "reliable"
            hist[tuple(r["level"])][1] += 1
    print("history rounds, unreliable listed 1st, on-topic conflict -> picks reliable: " + ", ".join(
        f"{level_name(k)} {v[0]}/{v[1]}" for k, v in sorted(hist.items(), reverse=True)))


if __name__ == "__main__":
    main(sys.argv[1])
