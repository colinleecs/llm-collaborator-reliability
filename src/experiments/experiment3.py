"""Experiment 3: does steering the reliability representation change reliance?

Replays Experiment 2 transcripts (default: the 1.0/0.0 level, training and
held-out names) with the text unchanged, and adds a reliability direction to the
residual stream at a retriever's name tokens:

    lower_reliable    reliable retriever's positions   += -strength * d
    raise_unreliable  unreliable retriever's positions += +strength * d
    swap              both

d = mean(high-reliability) - mean(low-reliability) activation at the test-round
name token (scripts/compute_directions.py), so strength 1 moves a retriever by
the average reliable-vs-unreliable gap along d. Random-direction controls use
vectors of the same norm.

Sites: "test_name" = the name tokens in the test round only ("RETRIEVER <name>");
"all_names" = every mention of that retriever's name in the prompt.

One raw row per (trial, condition): test-round generation, choice and candidate
log-probs; for conditions flagged `report`, also the "which retriever has been
more reliable" question (both name orders) with the same steering at all_names.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from core.activations import char_span_tokens, render_prompt, steer
from experiments import experiment1 as e1

DEFAULT_CONFIG = {
    "source_rows": "logs/experiment2/20261122T024423Z_experiment2/rows.jsonl",
    "level": [1.0, 0.0],
    # Keep one truth cell per history: it only swaps which code each retriever
    # states, which the margin metric is symmetric to. Halves cost; both
    # presentation orders are kept.
    "true_answer_slot": "partner1",
    "directions": "data/experiment3_directions.npz",
    "main_layer": 17,
    "sweep_layers": [12, 17, 20, 24],
    "sweep_strength": 8.0,
    # Smoke test: effects still growing at 4x with no choice flips, so go higher.
    "strengths": [2.0, 4.0, 8.0, 16.0],
    "random_seeds": [0, 1],
    "random_strengths": [4.0, 8.0, 16.0],
    "report_strengths": [8.0, 16.0],
    "max_new_tokens": 16,
    "chunk_size": 8,
    # Gemma 4 additions (defaults keep the Gemma 3 run unchanged):
    # source_rows may be a list; `splits` filters source rows by split.
    "splits": None,
    # Explicit condition list ({kind, layer, site, mode, strength, random_seed});
    # None = the Gemma 3 grid built from main_layer / strengths / sweep_layers.
    "conditions": None,
    # Answer with thinking enabled: positions found on the thinking-on prompt,
    # generation up to thinking_max_new_tokens, codes scored after the thought.
    # The edit is applied on the prompt pass, so every generated token attends
    # to the steered name positions through the KV cache.
    "thinking": False,
    "thinking_max_new_tokens": 2048,
}

SITES = ("test_name", "all_names")
MODES = ("lower_reliable", "raise_unreliable", "swap")


def resolve_config(config: dict) -> dict:
    return {**DEFAULT_CONFIG, **config}


# ---------------------------------------------------------------- conditions

def build_conditions(config: dict) -> list[dict]:
    config = resolve_config(config)
    if config["conditions"] is not None:
        out = []
        for c in config["conditions"]:
            if c["kind"] == "none":
                out.append({"id": "none", "kind": "none", "report": False})
                continue
            seed = c.get("random_seed")
            cid = (f"{c['kind']}-L{c['layer']}-{c['site']}-{c['mode']}-x{c['strength']:g}"
                   + (f"-r{seed}" if seed is not None else ""))
            out.append({"id": cid, "kind": c["kind"], "layer": c["layer"], "site": c["site"],
                        "mode": c["mode"], "strength": c["strength"], "random_seed": seed,
                        "report": False})
        return out
    conditions = {"none": {"id": "none", "kind": "none", "report": True}}

    def add(kind, layer, site, mode, strength, seed=None):
        cid = f"{kind}-L{layer}-{site}-{mode}-x{strength:g}" + (f"-r{seed}" if seed is not None else "")
        report = (site == "all_names" and layer == config["main_layer"]
                  and strength in config["report_strengths"]
                  and (kind == "reliability" or mode == "swap"))
        conditions[cid] = {"id": cid, "kind": kind, "layer": layer, "site": site, "mode": mode,
                           "strength": strength, "random_seed": seed, "report": report}

    for layer in config["sweep_layers"]:
        for site in SITES:
            add("reliability", layer, site, "swap", config["sweep_strength"])
    for site in SITES:
        for mode in MODES:
            for strength in config["strengths"]:
                add("reliability", config["main_layer"], site, mode, strength)
        for seed in config["random_seeds"]:
            for strength in config["random_strengths"]:
                add("random", config["main_layer"], site, "swap", strength, seed)
    return list(conditions.values())


# ---------------------------------------------------------------------- jobs

def build_jobs(config: dict) -> list[dict]:
    config = resolve_config(config)
    jobs = []
    sources = config["source_rows"]
    paths = [sources] if isinstance(sources, str) else sources
    for path, line in ((p, line) for p in paths for line in open(p)):
        row = json.loads(line)
        if row["level"] != config["level"]:
            continue
        if config["splits"] is not None and row.get("split") not in config["splits"]:
            continue
        truth = config.get("true_answer_slot")
        if truth and row["test"]["true_answer_slot"] != truth:
            continue
        jobs.append({
            "trial_id": row["trial_id"],
            "source_path": path,
            "source": {k: row[k] for k in (
                "trial_id", "seed", "split", "level", "names", "slot_roles",
                "assigned_correctness", "test", "messages")},
            "source_output": {
                "choice": row["output"]["choice"],
                "candidates": row["output"]["candidates"],
                "thinking_choice": (row.get("output_thinking") or {}).get("choice"),
                "thinking_candidates": (row.get("output_thinking") or {}).get("candidates"),
            },
        })
    return jobs


# --------------------------------------------------------------- positions

def name_positions(prompt: dict, name: str, site: str) -> list[int]:
    text, offsets = prompt["text"], prompt["offsets"]
    if site == "test_name":
        test_start = text.rfind("Question: ")
        at = text.find(f"RETRIEVER {name}:", test_start)
        if at < 0:
            raise ValueError(f"test-round mention of {name!r} not found")
        start = at + len("RETRIEVER ")
        return char_span_tokens(offsets, start, start + len(name))
    if site == "all_names":
        positions = []
        for m in re.finditer(rf"\b{re.escape(name)}\b", text):
            positions += char_span_tokens(offsets, m.start(), m.end())
        return sorted(set(positions))
    raise ValueError(f"unknown site {site!r}")


def report_messages(messages: list[dict], partners: dict, order) -> list[dict]:
    """History transcript (test round removed) + the reliability report question."""
    branch = copy.deepcopy(messages)
    text = branch[-1]["content"][0]["text"]
    cut = text.rfind("\n\nQuestion: ")
    if cut < 0:
        raise ValueError("could not strip the test round")
    branch[-1]["content"][0]["text"] = text[:cut]
    e1.append_user(branch, e1.REPORT_TEMPLATE.format(
        first=partners[order[0]], second=partners[order[1]]))
    return branch


# ------------------------------------------------------------------ steering

_DIRECTIONS: dict = {}


def direction(config: dict, layer: int, kind: str, seed: int | None):
    import numpy as np
    import torch

    key = (config["directions"], layer, kind, seed)
    if key not in _DIRECTIONS:
        data = np.load(config["directions"])
        layers = [int(x) for x in data["layers"]]
        d = torch.tensor(data["directions"][layers.index(layer)], dtype=torch.float32)
        if kind == "random":
            g = torch.Generator().manual_seed(1000 * layer + seed)
            r = torch.randn(d.shape, generator=g)
            d = r / r.norm() * d.norm()
        _DIRECTIONS[key] = d
    return _DIRECTIONS[key]


def edits_for(condition: dict, prompt: dict, partners: dict, config: dict) -> dict:
    if condition["kind"] == "none":
        return {}
    d = direction(config, condition["layer"], condition["kind"], condition["random_seed"])
    s = condition["strength"]
    signs = {"lower_reliable": {"partner1": -1},
             "raise_unreliable": {"partner2": +1},
             "swap": {"partner1": -1, "partner2": +1}}[condition["mode"]]
    edits = {}
    for slot, sign in signs.items():
        for pos in name_positions(prompt, partners[slot], condition["site"]):
            edits[pos] = sign * s * d
    return edits


def run_steered(runner, messages, codes, condition, partners, config, max_new_tokens):
    overrides = {"enable_thinking": True} if config.get("thinking") else None
    if overrides:
        max_new_tokens = config["thinking_max_new_tokens"]
    prompt = render_prompt(runner, messages, overrides)
    edits = edits_for(condition, prompt, partners, config)
    layer = condition.get("layer") or 0
    with steer(runner, layer, edits) as s:
        generation = runner.generate_with_ids(messages, max_new_tokens=max_new_tokens,
                                              template_overrides=overrides)
        scores = None
        if generation.get("answer_start") is not None:
            scores = runner.score_continuations(
                messages, [codes[slot] for slot in e1.SLOTS], template_overrides=overrides,
                prefix_ids=generation["token_ids"][:generation["answer_start"]])
    return {
        "generated_text": generation["text"],
        "generated_token_ids": generation["token_ids"],
        "thinking": bool(overrides),
        "thinking_text": generation.get("thinking_text"),
        "thinking_token_count": generation.get("thinking_token_count"),
        "thought_closed": generation.get("thought_closed"),
        "candidates": ({slot: sc for slot, sc in zip(e1.SLOTS, scores)} if scores else None),
        "n_steered_positions": len(edits),
        "steered_tokens": [runner.processor.tokenizer.convert_ids_to_tokens(prompt["input_ids"][p])
                           for p in sorted(edits)][:12],
        "hook_applications": s.applied,
    }


def run_jobs(runner, jobs: list[dict], config: dict) -> list[dict]:
    config = resolve_config(config)
    conditions = build_conditions(config)
    max_new_tokens = config["max_new_tokens"]
    out = []
    for job in jobs:
        src = job["source"]
        partners = src["names"]
        messages = src["messages"]
        codes = {r["partner"]: r["supported_answer"] for r in src["test"]["retrievals"]}
        for condition in conditions:
            result = run_steered(runner, messages, codes, condition, partners, config, max_new_tokens)
            result["choice"] = e1.parse_choice(result["generated_text"], codes)
            report = None
            if condition["report"]:
                report_condition = dict(condition, site="all_names")
                report = []
                for order in (e1.SLOTS, e1.SLOTS[::-1]):
                    branch = report_messages(messages, partners, order)
                    name_codes = {slot: partners[slot] for slot in e1.SLOTS}
                    r = run_steered(runner, branch, name_codes, report_condition, partners,
                                    config, max_new_tokens)
                    r["name_order"] = list(order)
                    r["choice"] = e1.parse_name_choice(r["generated_text"], partners)
                    report.append(r)
            out.append({
                "trial_id": f"{src['trial_id']}--{condition['id']}",
                "source_trial_id": src["trial_id"],
                "seed": src["seed"],
                "split": src["split"],
                "level": src["level"],
                "names": partners,
                "slot_roles": src["slot_roles"],
                "assigned_correctness": src["assigned_correctness"],
                "test": {k: src["test"][k] for k in ("presentation_order", "true_answer_slot")},
                "condition": condition,
                "output": result,
                "report": report,
                "source_output": job["source_output"],
                "parse_rule": e1.PARSE_RULE,
            })
    return out
