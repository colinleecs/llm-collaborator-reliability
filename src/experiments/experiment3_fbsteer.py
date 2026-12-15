"""Steering Gemma 4 at the feedback lines (follow-up to causal tracing).

Causal tracing (experiment3_trace) showed the decision-relevant reliability passes through
the history's "Correct answer: X" lines at layers ~28-36, never through the test-round
names. Here:

1. Direction (training histories): at layer L, the mean over feedback-line tokens of
   (activation in the original transcript - activation in its names-swapped twin),
   signed so that it points toward "Alice is the reliable one":
       d_L = mean over trials of  s * (orig - twin),  s = +1 if Alice is reliable else -1
2. Steering (different, held-out histories): add k * d_L at every feedback-line token,
   with the sign that pushes toward the UNRELIABLE retriever (−d if Alice is reliable,
   +d if Bob is), during the prompt and scoring passes. k = 1 moves the feedback lines by
   the average original-vs-twin difference. Control: random directions of the same norm.

Thinking off; codes scored after the source row's own (empty) thought prefix.
All jobs run in one chunk: the first job carries the training sources.
"""

from __future__ import annotations

import json

from core.activations import patch_residuals, render_prompt, steer
from experiments import experiment1 as e1
from experiments.experiment3_trace import capture_all, regions, score, swap_history_names

DEFAULT_CONFIG = {
    "source_rows": ["logs/experiment2/20261203T051915Z_gemma4_experiment2_replay/rows.jsonl",
                    "logs/experiment2/20261203T051915Z_gemma4_experiment2/rows.jsonl"],
    "levels": [[1.0, 0.0], [0.9, 0.1]],
    "train_seeds": [0, 1, 2, 3, 4, 5],
    "test_seeds": [6, 7, 8, 9, 10, 11],
    "split": "train",
    "conditions": [
        {"kind": "none"},
        {"kind": "direction", "layer": 32, "strength": 0.5},
        {"kind": "direction", "layer": 32, "strength": 1.0},
        {"kind": "direction", "layer": 32, "strength": 2.0},
        {"kind": "direction", "layer": 28, "strength": 1.0},
        {"kind": "random", "layer": 32, "strength": 1.0, "seed": 0},
        {"kind": "random", "layer": 32, "strength": 2.0, "seed": 0},
        {"kind": "twin_patch", "layer": 32},
    ],
    "chunk_size": 1000,
    # Thinking on: prompts rendered with enable_thinking (direction too), the model
    # writes its reasoning with the edit in place, codes scored after the thought.
    "thinking": False,
    "thinking_max_new_tokens": 2048,
}

KEEP = ("trial_id", "seed", "split", "level", "names", "slot_roles", "assigned_correctness",
        "test", "messages", "output", "history")


def resolve_config(config: dict) -> dict:
    return {**DEFAULT_CONFIG, **config}


def condition_id(c: dict) -> str:
    if c["kind"] == "none":
        return "none"
    if c["kind"] == "twin_patch":
        return f"twin_patch-feedback-L{c['layer']}"
    tail = f"-r{c['seed']}" if c["kind"] == "random" else ""
    return f"{c['kind']}-feedback-L{c['layer']}-x{c['strength']:g}{tail}"


def build_jobs(config: dict) -> list[dict]:
    config = resolve_config(config)
    train, test = [], []
    for path in config["source_rows"]:
        for line in open(path):
            r = json.loads(line)
            if r.get("split") != config["split"] or r["level"] not in config["levels"]:
                continue
            src = {k: r[k] for k in KEEP}
            if r["seed"] in config["train_seeds"]:
                train.append(src)
            elif r["seed"] in config["test_seeds"]:
                test.append(src)
    jobs = [{"trial_id": s["trial_id"], "source": s} for s in test]
    for i, job in enumerate(jobs):   # every chunk computes the direction itself
        if i % config["chunk_size"] == 0:
            job["train"] = train
    return jobs


def prepared(runner, src, overrides=None):
    messages = src["messages"]
    twin = swap_history_names(messages, src["names"])
    p, q = render_prompt(runner, messages, overrides), render_prompt(runner, twin, overrides)
    if len(p["input_ids"]) != len(q["input_ids"]):
        raise ValueError("twin prompt does not align")
    codes = {r["partner"]: r["supported_answer"] for r in src["test"]["retrievals"]}
    prefix = src["output"]["generated_token_ids"][:src["output"].get("answer_start") or 0]
    return messages, twin, p, q, codes, prefix, regions(p, src)["hist_feedback"]


def directions(runner, train, layers, overrides=None):
    import torch

    sums = {layer: None for layer in layers}
    n = 0
    for src in train:
        _, _, p, q, _, _, fb = prepared(runner, src, overrides)
        a, b = capture_all(runner, p["input_ids"], layers), capture_all(runner, q["input_ids"], layers)
        sign = 1.0 if src["names"]["partner1"] == "Alice" else -1.0
        idx = torch.tensor(fb, device=runner.model.device)
        for layer in layers:
            diff = (a[layer].index_select(0, idx) - b[layer].index_select(0, idx)).float().mean(0) * sign
            sums[layer] = diff if sums[layer] is None else sums[layer] + diff
        n += 1
    return {layer: (v / n).to("cpu") for layer, v in sums.items()}


def run_jobs(runner, jobs: list[dict], config: dict) -> list[dict]:
    import torch

    config = resolve_config(config)
    layers = sorted({c["layer"] for c in config["conditions"] if "layer" in c})
    train = next(j["train"] for j in jobs if "train" in j)
    overrides = {"enable_thinking": True} if config["thinking"] else None
    d = directions(runner, train, layers, overrides)
    norms = {layer: float(v.norm()) for layer, v in d.items()}

    def evaluate(messages, codes, prefix):
        """Margin (and, with thinking, the generated answer) under whatever hook is active."""
        if not overrides:
            return score(runner, messages, codes, prefix), None
        g = runner.generate_with_ids(messages, max_new_tokens=config["thinking_max_new_tokens"],
                                     template_overrides=overrides)
        if g.get("answer_start") is None:
            return None, g
        s = runner.score_continuations(messages, [codes[x] for x in e1.SLOTS], template_overrides=overrides,
                                       prefix_ids=g["token_ids"][:g["answer_start"]])
        return sum(s[0]["token_logprobs"]) - sum(s[1]["token_logprobs"]), g

    out = []
    for job in jobs:
        src = job["source"]
        messages, twin, p, q, codes, prefix, fb = prepared(runner, src, overrides)
        alice_reliable = src["names"]["partner1"] == "Alice"
        # push toward the unreliable retriever: toward "Bob reliable" if Alice is reliable
        sign = -1.0 if alice_reliable else 1.0
        cf = None
        for c in config["conditions"]:
            kind = c["kind"]
            applied = None
            if kind == "none":
                m, g = evaluate(messages, codes, prefix)
            elif kind == "twin_patch":
                if cf is None:
                    cf = capture_all(runner, q["input_ids"], [c["layer"]])
                with patch_residuals(runner, {c["layer"]: {i: cf[c["layer"]][i] for i in fb}}) as h:
                    m, g = evaluate(messages, codes, prefix)
                applied = h.applied
            else:
                vec = d[c["layer"]]
                if kind == "random":
                    g = torch.Generator().manual_seed(1000 * c["layer"] + c["seed"])
                    r = torch.randn(vec.shape, generator=g)
                    vec = r / r.norm() * vec.norm()
                delta = sign * c["strength"] * vec
                with steer(runner, c["layer"], {i: delta for i in fb}) as h:
                    m, g = evaluate(messages, codes, prefix)
                applied = h.applied
            out.append({
                "trial_id": f"{src['trial_id']}--{condition_id(c)}",
                "source_trial_id": src["trial_id"], "seed": src["seed"], "split": "test_seeds",
                "level": src["level"], "names": src["names"],
                "test": {"presentation_order": src["test"]["presentation_order"],
                         "true_answer_slot": src["test"]["true_answer_slot"]},
                "condition": {"id": condition_id(c), **c},
                "output": {"candidates_margin": m,
                           "choice": e1.parse_choice(g["text"], codes) if g else None,
                           "generated_text": g["text"] if g else None,
                           "thinking_text": g.get("thinking_text") if g else None,
                           "thinking_token_count": g.get("thinking_token_count") if g else None,
                           "thought_closed": g.get("thought_closed") if g else None,
                           "thinking": bool(overrides), "hook_applications": applied,
                           "n_feedback_tokens": len(fb), "steered_tokens": [
                               runner.processor.tokenizer.convert_ids_to_tokens(p["input_ids"][i]) for i in fb[:8]]},
                "direction_norms": norms, "n_train_trials": len(train),
            })
        del cf
    return out
