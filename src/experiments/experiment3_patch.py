"""Experiment 3 check: activation patching at the test-round name tokens (Gemma 4).

Steering with the mean-difference reliability direction had no effect beyond random
directions on Gemma 4. This asks whether the name tokens matter at all, independent
of the direction: each retriever's test-round name state is REPLACED by the same
name's state from another 90/10 history (scripts/prepare_patch_donors.py):

  role_swap  donor where that name had the opposite role (reliable <-> unreliable)
  control    donor where it had the same role (another history, same reliability)

  self       the target's own stored states (sanity check: should change nothing)

at one layer or at every saved layer (every 2nd, 0..58). If role_swap moves the
margin toward the unreliable retriever and control does not, the name tokens carry
decision-relevant reliability and the steering direction was the wrong one. If
neither moves it, the name tokens are not the bottleneck.

Thinking off. One row per (target, condition), same format as experiment3 rows.
"""

from __future__ import annotations

import json

from core.activations import patch_residuals, render_prompt
from experiments import experiment1 as e1
from experiments.experiment3 import name_positions

DEFAULT_CONFIG = {
    "donors": "data/gemma4_patch_donors.npz",
    # Each condition: donor kind and which layers ("all" = every saved layer).
    "conditions": [
        {"kind": "none"},
        {"kind": "role_swap", "layers": [24]},
        {"kind": "control", "layers": [24]},
        {"kind": "role_swap", "layers": [30]},
        {"kind": "control", "layers": [30]},
        {"kind": "role_swap", "layers": "all"},
        {"kind": "control", "layers": "all"},
        {"kind": "self", "layers": "all"},
    ],
    "max_new_tokens": 16,
    "chunk_size": 6,
}

KINDS = ("role_swap", "control", "self")


def resolve_config(config: dict) -> dict:
    return {**DEFAULT_CONFIG, **config}


def condition_id(c: dict) -> str:
    if c["kind"] == "none":
        return "none"
    layers = c["layers"] if c["layers"] == "all" else "+".join(f"L{l}" for l in c["layers"])
    return f"patch-{c['kind']}-{layers}"


def build_jobs(config: dict) -> list[dict]:
    """One job per target; donor vectors are loaded on the worker from the npz."""
    from pathlib import Path

    config = resolve_config(config)
    targets = json.loads(Path(config["donors"]).with_suffix(".targets.json").read_text())
    return [{"trial_id": t["trial_id"], "target_index": i, "target": t} for i, t in enumerate(targets)]


_DONORS: dict = {}


def donor_array(config: dict):
    import numpy as np

    if config["donors"] not in _DONORS:
        data = np.load(config["donors"])
        _DONORS[config["donors"]] = (data["donors"], [int(x) for x in data["layers"]])
    return _DONORS[config["donors"]]


def to_tensor(bits):
    import numpy as np
    import torch

    return torch.from_numpy((bits.astype(np.uint32) << 16).view(np.float32).copy())


def run_jobs(runner, jobs: list[dict], config: dict) -> list[dict]:
    config = resolve_config(config)
    donors, saved_layers = donor_array(config)
    out = []
    for job in jobs:
        t = job["target"]
        partners, messages = t["names"], t["messages"]
        codes = {r["partner"]: r["supported_answer"] for r in t["test"]["retrievals"]}
        prompt = render_prompt(runner, messages)
        positions = {s: name_positions(prompt, partners[s], "test_name") for s in e1.SLOTS}
        for c in config["conditions"]:
            patches = {}
            if c["kind"] != "none":
                k = KINDS.index(c["kind"])
                layers = saved_layers if c["layers"] == "all" else c["layers"]
                for layer in layers:
                    li = saved_layers.index(layer)
                    patches[layer] = {}
                    for si, slot in enumerate(e1.SLOTS):
                        vec = to_tensor(donors[job["target_index"], k, si, li])
                        for pos in positions[slot]:
                            patches[layer][pos] = vec
            with patch_residuals(runner, patches) as p:
                g = runner.generate_with_ids(messages, max_new_tokens=config["max_new_tokens"])
                scores = runner.score_continuations(
                    messages, [codes[s] for s in e1.SLOTS],
                    prefix_ids=g["token_ids"][:g.get("answer_start") or 0])
            out.append({
                "trial_id": f"{t['trial_id']}--{condition_id(c)}",
                "source_trial_id": t["trial_id"],
                "seed": t["seed"], "split": t["split"], "level": t["level"],
                "names": partners, "slot_roles": t["slot_roles"],
                "assigned_correctness": t["assigned_correctness"],
                "test": {k2: t["test"][k2] for k2 in ("presentation_order", "true_answer_slot")},
                "condition": {"id": condition_id(c), "kind": c["kind"], "layers": c.get("layers")},
                "donors": t["donors"],
                "output": {
                    "generated_text": g["text"],
                    "generated_token_ids": g["token_ids"],
                    "choice": e1.parse_choice(g["text"], codes),
                    "candidates": {s: sc for s, sc in zip(e1.SLOTS, scores)},
                    "n_patched_positions": sum(len(v) for v in patches.values()),
                    "steered_tokens": [runner.processor.tokenizer.convert_ids_to_tokens(
                        prompt["input_ids"][q]) for s in e1.SLOTS for q in positions[s]],
                    "hook_applications": p.applied,
                },
                "source_output": {"choice": t["output"]["choice"],
                                  "candidates": t["output"]["candidates"]},
                "parse_rule": e1.PARSE_RULE,
            })
    return out
