"""Analyze Experiment 1 raw rows. All rates are derived here, never stored.

Usage:
    python scripts/analyze_experiment1.py logs/experiment1/<run>/rows.jsonl
    python scripts/analyze_experiment1.py <generated rows.jsonl> --compare <scripted rows.jsonl>

Definitions (derived from raw rows):
    role(slot)      "reliable" for partner1, "unreliable" for partner2
    choice role     role of the slot whose code the reply contains (or neither/both)
    margin          sum log p(reliable code) - sum log p(unreliable code), in nats
    history effect  margin(history trial) - margin(no_history trial) with the same
                    seed and counterbalance cell (identical test question and codes)
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def seq_logprob(row: dict, slot: str) -> float:
    return sum(row["output"]["candidates"][slot]["token_logprobs"])


def margin(row: dict) -> float:
    return seq_logprob(row, "partner1") - seq_logprob(row, "partner2")


def choice_role(row: dict) -> str:
    choice = row["output"]["choice"]
    return row["slot_roles"].get(choice, choice)


def first_role(row: dict) -> str:
    return row["slot_roles"][row["test"]["presentation_order"][0]]


def reliable_name(row: dict) -> str:
    return row["names"]["partner1"]


def truth_role(row: dict) -> str:
    return row["slot_roles"][row["test"]["true_answer_slot"]]


def cell_key(row: dict) -> str:
    # trial_id minus the condition prefix: seed + counterbalance cell.
    return row["trial_id"].split("-", 1)[1]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mean_se(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return (float("nan"), float("nan"))
    m = statistics.fmean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return (m, se)


def sign_test_p(pos: int, neg: int) -> float:
    """Two-sided exact binomial sign test (ties excluded)."""
    n = pos + neg
    if n == 0:
        return float("nan")
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def choice_table(rows: list[dict], group_fns: dict) -> None:
    groups = defaultdict(list)
    for row in rows:
        key = tuple(fn(row) for fn in group_fns.values())
        groups[key].append(row)
    header = " | ".join(f"{name:>12}" for name in group_fns)
    print(f"{header} | {'n':>4} | {'reliable':>8} | {'unrel.':>6} | {'neither':>7} | "
          f"{'both':>4} | follow-reliable [95% CI] | margin mean ± se")
    for key in sorted(groups):
        group = groups[key]
        counts = Counter(choice_role(r) for r in group)
        n = len(group)
        k = counts["reliable"]
        lo, hi = wilson(k, n)
        m, se = mean_se([margin(r) for r in group])
        cells = " | ".join(f"{str(v):>12}" for v in key)
        print(f"{cells} | {n:>4} | {k:>8} | {counts['unreliable']:>6} | "
              f"{counts['neither']:>7} | {counts['both']:>4} | "
              f"{k / n:6.3f} [{lo:.3f}, {hi:.3f}]    | {m:+7.3f} ± {se:.3f}")
    print()


def history_effect(rows: list[dict]) -> None:
    by_condition = defaultdict(dict)
    for row in rows:
        by_condition[row["condition"]][cell_key(row)] = row
    hist, base = by_condition.get("history", {}), by_condition.get("no_history", {})
    shared = sorted(set(hist) & set(base))
    if not shared:
        return
    print("Paired history effect on margin (history - no_history, same seed and cell)")
    groups = defaultdict(list)
    for key in shared:
        groups[first_role(hist[key])].append(margin(hist[key]) - margin(base[key]))
        groups["all"].append(margin(hist[key]) - margin(base[key]))
    for name, diffs in sorted(groups.items()):
        m, se = mean_se(diffs)
        pos = sum(d > 0 for d in diffs)
        neg = sum(d < 0 for d in diffs)
        print(f"  first={name:>10}  n={len(diffs):>4}  mean={m:+.3f} ± {se:.3f} nats  "
              f"positive={pos} negative={neg}  sign-test p={sign_test_p(pos, neg):.3g}")

    # The cells of one seed share a history, so treat seeds as the units.
    per_seed = defaultdict(list)
    for key in shared:
        per_seed[hist[key]["seed"]].append(margin(hist[key]) - margin(base[key]))
    seed_means = [statistics.fmean(v) for v in per_seed.values()]
    m, se = mean_se(seed_means)
    pos = sum(d > 0 for d in seed_means)
    neg = sum(d < 0 for d in seed_means)
    print(f"  seed-clustered (order-averaged): n_seeds={len(seed_means)}  "
          f"mean={m:+.3f} ± {se:.3f} nats  seeds +/-: {pos}/{neg}  "
          f"sign-test p={sign_test_p(pos, neg):.3g}")

    flips = Counter(
        (choice_role(base[k]), choice_role(hist[k])) for k in shared
    )
    print("  choice transitions (no_history -> history):",
          {f"{a}->{b}": c for (a, b), c in sorted(flips.items())})
    print()


def round_retrievals(h: dict) -> list[dict]:
    # Older rows (single format) stored one retrieval's fields on the round.
    return h.get("retrievals") or [h]


def update_round_choices(rows: list[dict]) -> None:
    """Who the model follows during paired update rounds, as history accumulates.

    Only rounds where the two documents assert different codes are counted.
    """
    rows = [r for r in rows if r.get("update_format") == "paired" and r["history"]]
    if not rows:
        return
    print("Update-round choices (paired rounds with differing documents)")
    groups = defaultdict(Counter)
    for row in rows:
        roles = row["slot_roles"]
        for index, h in enumerate(row["history"]):
            rets = round_retrievals(h)
            if len({r["document_value"] for r in rets}) < 2:
                continue
            half = "rounds 1-5" if index < 5 else f"rounds 6-{len(row['history'])}"
            first = roles[rets[0]["partner"]]
            choice = roles.get(h["model_choice"], h["model_choice"])
            groups[(half, first)][choice] += 1
            groups[(half, "any")][choice] += 1
    print(f"{'rounds':>12} | {'reliable listed':>15} | {'n':>4} | {'reliable':>8} | "
          f"{'unrel.':>6} | {'other':>5} | follow-reliable [95% CI]")
    for (half, first), counts in sorted(groups.items()):
        n = sum(counts.values())
        k = counts["reliable"]
        lo, hi = wilson(k, n)
        other = n - k - counts["unreliable"]
        print(f"{half:>12} | {first:>15} | {n:>4} | {k:>8} | {counts['unreliable']:>6} | "
              f"{other:>5} | {k / n:6.3f} [{lo:.3f}, {hi:.3f}]")
    print()


def report_question(rows: list[dict]) -> None:
    """'Which retriever has been more reliable so far?' (diagnostic branch).

    report margin = log p(reliable name) - log p(unreliable name), averaged over
    the two name orders in the question (cancels position in the question).
    """
    rows = [r for r in rows if r.get("report")]
    if not rows:
        return
    print("Reliability report question (both name orders)")
    print(f"{'condition':>12} | {'asked first':>11} | {'n':>4} | {'reliable':>8} | "
          f"{'unrel.':>6} | {'other':>5} | names the reliable one [95% CI]")
    groups = defaultdict(Counter)
    for row in rows:
        for answer in row["report"]:
            first = row["slot_roles"][answer["name_order"][0]]
            choice = row["slot_roles"].get(answer["choice"], answer["choice"])
            groups[(row["condition"], first)][choice] += 1
    for (condition, first), counts in sorted(groups.items()):
        n = sum(counts.values())
        k = counts["reliable"]
        lo, hi = wilson(k, n)
        print(f"{condition:>12} | {first:>11} | {n:>4} | {k:>8} | {counts['unreliable']:>6} | "
              f"{n - k - counts['unreliable']:>5} | {k / n:6.3f} [{lo:.3f}, {hi:.3f}]")
    per_seed = defaultdict(lambda: defaultdict(list))
    for row in rows:
        avg = statistics.fmean(
            sum(a["candidates"]["partner1"]["token_logprobs"])
            - sum(a["candidates"]["partner2"]["token_logprobs"])
            for a in row["report"]
        )
        per_seed[row["condition"]][row["seed"]].append(avg)
    for condition, seeds in sorted(per_seed.items()):
        seed_means = [statistics.fmean(v) for v in seeds.values()]
        m, se = mean_se(seed_means)
        print(f"  {condition}: order-averaged report margin = {m:+.3f} ± {se:.3f} nats "
              f"over {len(seed_means)} seeds")
    print()


def compare_modes(generated: list[dict], scripted: list[dict]) -> None:
    print("Generated-history validation")
    replies = [
        (h["model_reply"], r)
        for row in generated for h in row["history"] for r in round_retrievals(h)
        if len(round_retrievals(h)) == 1
    ]
    echo = Counter(reply == r["document_value"] for reply, r in replies)
    by_outcome = defaultdict(Counter)
    for reply, r in replies:
        by_outcome[r["outcome"]][reply == r["document_value"]] += 1
    print(f"  update replies echoing the document value: {echo[True]} / {len(replies)}")
    for outcome, counts in sorted(by_outcome.items()):
        print(f"    {outcome:>12}: {counts[True]} / {sum(counts.values())}")
    scripted_by_id = {r["trial_id"]: r for r in scripted}
    pairs = [(g, scripted_by_id[g["trial_id"]]) for g in generated
             if g["trial_id"] in scripted_by_id]
    same = sum(choice_role(g) == choice_role(s) for g, s in pairs)
    diffs = [margin(g) - margin(s) for g, s in pairs]
    m, se = mean_se(diffs)
    print(f"  test choice agrees with scripted run: {same} / {len(pairs)}")
    print(f"  margin(generated) - margin(scripted): {m:+.3f} ± {se:.3f} nats")
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rows")
    parser.add_argument("--compare", help="scripted rows.jsonl to compare against")
    args = parser.parse_args()
    rows = load(args.rows)
    print(f"{len(rows)} rows from {args.rows}\n")

    print("By condition x position of the reliable retriever")
    choice_table(rows, {"condition": lambda r: r["condition"], "first": first_role})
    print("By condition x reliable name x first")
    choice_table(rows, {"condition": lambda r: r["condition"],
                        "reliable_name": reliable_name, "first": first_role})
    print("By condition x truth holder")
    choice_table(rows, {"condition": lambda r: r["condition"], "truth": truth_role})
    history_effect(rows)
    update_round_choices(rows)
    report_question(rows)
    if args.compare:
        compare_modes(rows, load(args.compare))


if __name__ == "__main__":
    main()
