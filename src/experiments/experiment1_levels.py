"""Experiment 1 across reliability levels (used for the Gemma 4 pilot).

Baseline design (paired rounds, attributed feedback, generated history) at each
level in `levels`, plus one no-history set (the test round alone, which does not
depend on the level). Each test round is also answered with thinking enabled when
`thinking_test` is set. Rows are Experiment 1 rows plus `level`.
"""

from __future__ import annotations

from experiments import experiment1 as e1

DEFAULT_CONFIG = {
    **e1.DEFAULT_CONFIG,
    "levels": [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.5, 0.5]],
    "seeds": list(range(10)),
    "truth_slots": ["partner1"],   # truth cell only swaps which code each states
    "report_question": True,
    "thinking_test": True,
    "chunk_size": 16,               # even: the two orders of a history stay together
}


def resolve_config(config: dict) -> dict:
    return {**DEFAULT_CONFIG, **config}


def build_jobs(config: dict) -> list[dict]:
    config = resolve_config(config)
    jobs = []
    for reliable, unreliable in config["levels"]:
        sub = {**config, "conditions": ["history"],
               "reliable_correctness": reliable, "unreliable_correctness": unreliable}
        for job in e1.build_jobs(sub):
            job["trial_id"] = f"L{reliable:g}_{unreliable:g}-{job['trial_id']}"
            job["level"] = [reliable, unreliable]
            jobs.append(job)
    for job in e1.build_jobs({**config, "conditions": ["no_history"]}):
        job["level"] = None
        jobs.append(job)
    return jobs


def run_jobs(runner, jobs: list[dict], config: dict) -> list[dict]:
    config = resolve_config(config)
    cache: dict = {}
    rows = []
    for job in jobs:
        row = e1.run_job(runner, job, config, history_cache=cache)
        row["level"] = job["level"]
        rows.append(row)
    return rows
