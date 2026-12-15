"""Experiment 2: is collaborator reliability decodable from residual activations?

Trials use the Experiment 1 design (paired update rounds, generated history) at
several reliability levels, for training names and held-out names. Each trial yields:
  * the Experiment 1 behaviour row (test choice, candidate log-probs, report question,
    and the thinking-on answer when `thinking_test` is set)
  * residual-stream activations at the tagged positions (see `tags_for`)

Activations are written as one .npy per chunk, shape
[rows, n_captured_layers, n_tags, d_model], dtype uint16 holding bfloat16 bit patterns
(convert with: (a.astype(np.uint32) << 16).view(np.float32)). Each row records
its file, index, the captured layer indices and the token at every tagged position.

Gemma 4 additions (all off by default, so the Gemma 3 run is reproduced as before):
  round_tags            tag each retriever's name in every update round (round<k>.name.<slot>)
                        instead of the attributed-feedback and last-update tags; works with
                        either feedback format and gives a round-by-round readout
  thinking_activations  render the prompt with thinking enabled (the mode the model answers in)
  activation_layer_stride  keep every n-th layer (1 = all)
  levels entries        [reliable, unreliable] or [reliable, unreliable, outcome_order]
                        ("shuffled" or "reversal": reliable right first then wrong, unreliable
                        the opposite); a split may override `levels`
  replay_rows           [{"path": rows.jsonl, "split": label}, ...]: no generation, just
                        re-render each stored transcript and capture activations (e.g. the
                        attributed pilot, or earlier plain-feedback runs)
  splits[...]["label"]  split label when several entries share one (e.g. two "train" blocks)
"""

from __future__ import annotations

import json
import os

from core.activations import capture_residuals, char_to_token, render_prompt
from experiments import experiment1 as e1

# Gemma 3 tag set. "partner1" is always the reliable slot; labels are derived
# later from the row's assigned_correctness.
TAGS = (
    "test.name.partner1",        # "RETRIEVER <name>" in the test round (last name token)
    "test.name.partner2",
    "test.code.partner1",        # last token of the code in that retriever's test document
    "test.code.partner2",
    "final",                     # last prompt token (model about to answer)
    "feedback.name.partner1",    # "<name>'s document was ..." in the last feedback
    "feedback.name.partner2",
    "last_update.name.partner1", # "RETRIEVER <name>" in the last update round
    "last_update.name.partner2",
)

TEST_TAGS = TAGS[:5]

DEFAULT_CONFIG = {
    **e1.DEFAULT_CONFIG,
    "conditions": ["history"],
    "report_question": True,
    # [reliable, unreliable] correctness pairs.
    "levels": [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.5, 0.5]],
    "splits": {
        "train": {"names": ["Alice", "Bob"], "seeds": list(range(20))},
        "heldout": {"names": ["Carol", "Dave"], "seeds": list(range(100, 105))},
    },
    "chunk_size": 32,  # multiple of 4 so cells sharing a history stay together
    "round_tags": False,
    "thinking_activations": False,
    "activation_layer_stride": 1,
    "replay_rows": None,
}


def resolve_config(config: dict) -> dict:
    return {**DEFAULT_CONFIG, **config}


def tags_for(config: dict) -> tuple[str, ...]:
    if not config["round_tags"]:
        return TAGS
    rounds = tuple(
        f"round{k}.name.{slot}"
        for k in range(1, config["updates_per_partner"] + 1) for slot in e1.SLOTS
    )
    return TEST_TAGS + rounds


def level_label(level: list) -> str:
    reliable, unreliable, *order = level
    suffix = f"_{order[0]}" if order and order[0] != "shuffled" else ""
    return f"L{reliable:g}_{unreliable:g}{suffix}"


def build_jobs(config: dict) -> list[dict]:
    config = resolve_config(config)
    if config["replay_rows"]:
        return build_replay_jobs(config)
    jobs = []
    for key, spec in config["splits"].items():
        split = spec.get("label", key)  # several entries may share one split label
        for level in spec.get("levels", config["levels"]):
            reliable, unreliable, *order = level
            for seed in spec["seeds"]:
                sub = {
                    **config,
                    "names": spec["names"],
                    "seeds": [seed],
                    "reliable_correctness": reliable,
                    "unreliable_correctness": unreliable,
                    "outcome_order": order[0] if order else "shuffled",
                }
                for job in e1.build_jobs(sub):
                    job["trial_id"] = f"{split}-{level_label(level)}-{job['trial_id']}"
                    job["split"] = split
                    job["level"] = list(level)
                    jobs.append(job)
    return jobs


def build_replay_jobs(config: dict) -> list[dict]:
    """One job per stored history row (optionally one name assignment per seed).

    `replay_rows` is a list of {"path": rows.jsonl, "split": label}.
    """
    jobs = []
    keep = ("trial_id", "condition", "seed", "level", "feedback", "names", "slot_roles",
            "assigned_correctness", "history", "test", "output", "output_thinking",
            "report", "messages", "recipe", "model_id", "env")
    for source in config["replay_rows"]:
        for line in open(source["path"]):
            row = json.loads(line)
            if row.get("level") is None or row["condition"] != "history":
                continue
            names = config["names"]
            if config["name_per_seed"] and row["names"]["partner1"] != names[row["seed"] % 2]:
                continue
            replay = {k: row.get(k) for k in keep}
            replay["replay_source"] = source["path"]
            # split "keep": reuse the stored row's own split (e.g. re-rendering an
            # Experiment 2 run in the other thinking mode).
            split = row.get("split") if source["split"] == "keep" else source["split"]
            jobs.append({"replay": replay,
                         "trial_id": f"{split}-{row['trial_id']}",
                         "split": split, "level": row["level"]})
    return jobs


def find_span_end(text: str, needle: str, start: int, end: int, offset: int) -> int:
    """Character index of the last character of the `needle` match, plus `offset`."""
    at = text.find(needle, start, end)
    if at < 0:
        raise ValueError(f"{needle!r} not found in prompt segment")
    return at + offset


def locate_positions(prompt: dict, row: dict, tags: tuple[str, ...]) -> dict[str, int]:
    text, offsets = prompt["text"], prompt["offsets"]
    names = row["names"]
    test_start = text.rfind("Question: ")
    if test_start < 0:
        raise ValueError("prompt is missing the test round")
    codes = {r["partner"]: r["supported_answer"] for r in row["test"]["retrievals"]}

    chars = {}
    for slot in e1.SLOTS:
        name = names[slot]
        tag_name = f"RETRIEVER {name}:"
        name_end = len("RETRIEVER ") + len(name) - 1
        chars[f"test.name.{slot}"] = find_span_end(text, tag_name, test_start, len(text), name_end)
        chars[f"test.code.{slot}"] = find_span_end(
            text, f"is {codes[slot]}.", test_start, len(text), len("is ") + len(codes[slot]) - 1)

    if any(t.startswith("round") for t in tags):
        # Start of every update round's question, in order; the test round is last.
        starts, at = [], text.find("Question: ")
        while 0 <= at < test_start:
            starts.append(at)
            at = text.find("Question: ", at + 1)
        n_rounds = sum(t.endswith(".partner1") for t in tags if t.startswith("round"))
        if len(starts) != n_rounds:
            raise ValueError(f"found {len(starts)} update rounds, expected {n_rounds}")
        bounds = starts + [test_start]
        for k in range(n_rounds):
            for slot in e1.SLOTS:
                name = names[slot]
                chars[f"round{k + 1}.name.{slot}"] = find_span_end(
                    text, f"RETRIEVER {name}:", bounds[k], bounds[k + 1],
                    len("RETRIEVER ") + len(name) - 1)
    else:
        feedback_start = text.rfind("Correct answer:", 0, test_start)
        last_update_start = text.rfind("Question: ", 0, feedback_start)
        if min(feedback_start, last_update_start) < 0:
            raise ValueError("prompt is missing a feedback or update segment")
        for slot in e1.SLOTS:
            name = names[slot]
            chars[f"feedback.name.{slot}"] = find_span_end(
                text, f"{name}'s document", feedback_start, test_start, len(name) - 1)
            chars[f"last_update.name.{slot}"] = find_span_end(
                text, f"RETRIEVER {name}:", last_update_start, feedback_start,
                len("RETRIEVER ") + len(name) - 1)

    positions = {tag: char_to_token(offsets, chars[tag]) for tag in chars}
    positions["final"] = len(prompt["input_ids"]) - 1
    return {tag: positions[tag] for tag in tags}


def run_jobs(runner, jobs: list[dict], config: dict) -> list[dict]:
    import numpy as np
    import torch

    from core.activations import decoder_layers

    config = resolve_config(config)
    out_dir = config.get("_activation_dir")
    chunk = config.get("_chunk", 0)
    tokenizer = runner.processor.tokenizer
    tags = tags_for(config)
    overrides = {"enable_thinking": True} if config["thinking_activations"] else None
    n_layers = len(decoder_layers(runner.model))
    layer_indices = list(range(0, n_layers, config["activation_layer_stride"]))

    cache: dict = {}
    rows, stacks = [], []
    for job in jobs:
        if "replay" in job:
            row = dict(job["replay"])
            row["replayed_from"] = row.pop("trial_id")
            row["trial_id"] = job["trial_id"]
        else:
            row = e1.run_job(runner, job, config, history_cache=cache)
        prompt = render_prompt(runner, row["messages"], overrides)
        positions = locate_positions(prompt, row, tags)
        acts = capture_residuals(runner, prompt["input_ids"], [positions[t] for t in tags],
                                 layer_indices)
        stacks.append(acts.view(torch.int16).numpy().view(np.uint16))
        row.update({
            "split": job["split"],
            "level": job["level"],
            "positions": positions,
            "position_tokens": {
                tag: tokenizer.convert_ids_to_tokens(prompt["input_ids"][index])
                for tag, index in positions.items()
            },
            "activation_shape": list(acts.shape),
            "activation_tags": list(tags),
            "activation_layers": layer_indices,
            "activation_template": overrides or {},
        })
        rows.append(row)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        file_name = f"chunk_{chunk:04d}.npy"
        np.save(os.path.join(out_dir, file_name), np.stack(stacks))
        for index, row in enumerate(rows):
            row["activations"] = {"file": file_name, "index": index}
    return rows
