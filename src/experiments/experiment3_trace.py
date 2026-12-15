"""Causal tracing on Gemma 4: where does the reliability that drives the decision live?

For each Experiment 2 transcript (plain feedback, thinking off) build a counterfactual
twin: identical text except the two retriever names are swapped in every HISTORY round
("RETRIEVER Alice:" <-> "RETRIEVER Bob:"), so the other retriever has the good record.
The test round is unchanged. Names are single tokens, so the two prompts align token by
token and differ only at the history name tags.

Then, for each prompt region and each sampled layer, run the ORIGINAL prompt with that
region's residual stream at that layer replaced by the twin's, and score both test codes.
Normalised effect = (m_clean - m_patched) / (m_clean - m_twin): 0 = no change, 1 = the
patch alone carries the full flip. Regions:

  hist_names     the name tokens in history round headers (the only input difference)
  hist_docs      the retrieved documents in the history
  hist_replies   the model's own answers in the history
  hist_feedback  "Correct answer: X" lines
  hist_other     questions, instructions and chat-template tokens in the history
  test_names     the two name tokens in the test round
  test_rest      the rest of the test round (question, documents, instruction, prompt end)
  history        all history positions;  all  every position (sanity: equals the twin)

No generation: codes are scored after the source row's own (empty) thought prefix.
"""

from __future__ import annotations

import copy
import re

from core.activations import decoder_layers, patch_residuals, render_prompt
from experiments import experiment1 as e1

DEFAULT_CONFIG = {
    "source_rows": ["logs/experiment2/20261203T051915Z_gemma4_experiment2_replay/rows.jsonl",
                    "logs/experiment2/20261203T051915Z_gemma4_experiment2/rows.jsonl"],
    "levels": [[1.0, 0.0], [0.9, 0.1]],
    "seeds": [0, 1, 2, 3, 4, 5],
    "split": "train",
    "layers": [0, 4, 8, 12, 16, 20, 22, 24, 26, 28, 32, 36, 40, 48, 56, 59],
    "chunk_size": 6,
}

REGIONS = ("hist_names", "hist_docs", "hist_replies", "hist_feedback", "hist_other",
           "test_names", "test_rest", "history", "all")


def resolve_config(config: dict) -> dict:
    return {**DEFAULT_CONFIG, **config}


def build_jobs(config: dict) -> list[dict]:
    import json

    config = resolve_config(config)
    jobs = []
    for path in config["source_rows"]:
        for line in open(path):
            r = json.loads(line)
            if (r.get("split") != config["split"] or r["level"] not in config["levels"]
                    or r["seed"] not in config["seeds"]):
                continue
            jobs.append({"trial_id": r["trial_id"], "source": {k: r[k] for k in (
                "trial_id", "seed", "split", "level", "names", "slot_roles", "assigned_correctness",
                "test", "messages", "output", "history")}})
    return jobs


# ------------------------------------------------------------------ prompts

def swap_history_names(messages: list[dict], names: dict) -> list[dict]:
    """Swap the two names in every history header; the test round is left as is."""
    a, b = names["partner1"], names["partner2"]
    out = copy.deepcopy(messages)
    last = len(out) - 1

    def swap(text):
        text = text.replace(f"RETRIEVER {a}:", "RETRIEVER \0A:").replace(f"RETRIEVER {b}:", f"RETRIEVER {a}:")
        return text.replace("RETRIEVER \0A:", f"RETRIEVER {b}:")

    for i, m in enumerate(out):
        if m["role"] != "user":
            continue
        text = m["content"][0]["text"]
        if i == last:   # feedback of round 10 + the test round: swap only before the test question
            cut = text.rfind("Question: ")
            m["content"][0]["text"] = swap(text[:cut]) + text[cut:]
        else:
            m["content"][0]["text"] = swap(text)
    return out


def regions(prompt: dict, row: dict) -> dict[str, list[int]]:
    """Token positions of each region, from character spans in the rendered prompt."""
    text, offsets = prompt["text"], prompt["offsets"]
    n = len(prompt["input_ids"])
    test_start = text.rfind("Question: ")
    spans = {k: [] for k in ("hist_names", "hist_docs", "hist_replies", "hist_feedback", "test_names")}
    names = [row["names"]["partner1"], row["names"]["partner2"]]
    name_re = "|".join(re.escape(x) for x in names)
    for m in re.finditer(rf"RETRIEVER ({name_re}):\n([^\n]*)", text):
        key = "hist" if m.start() < test_start else "test"
        spans[f"{key}_names"].append((m.start(1), m.end(1)))
        if key == "hist":
            spans["hist_docs"].append((m.start(2), m.end(2)))
    for m in re.finditer(r"Correct answer: [A-Z]+-\d+", text[:test_start]):
        spans["hist_feedback"].append((m.start(), m.end()))
    # Model replies: the i-th reply follows the i-th round's last document line.
    pos = 0
    rounds = [m for m in re.finditer(r"Answer with only the answer code\.", text[:test_start])]
    for h, rd in zip(row["history"], rounds):
        reply = h["model_reply"]
        at = text.find(reply, rd.end())
        if at < 0:
            raise ValueError(f"reply {reply!r} not found")
        spans["hist_replies"].append((at, at + len(reply)))
        pos = at
    del pos

    def to_tokens(char_spans):
        out = set()
        for s, e in char_spans:
            out.update(i for i, (a, b) in enumerate(offsets) if a < e and b > s and b > a)
        return out

    tok = {k: to_tokens(v) for k, v in spans.items()}
    test_tok = {i for i, (a, b) in enumerate(offsets) if a >= test_start or b > test_start}
    test_tok |= set(range(max(test_tok, default=n), n))
    hist_tok = set(range(n)) - test_tok
    used = tok["hist_names"] | tok["hist_docs"] | tok["hist_replies"] | tok["hist_feedback"]
    out = {
        "hist_names": tok["hist_names"], "hist_docs": tok["hist_docs"], "hist_replies": tok["hist_replies"],
        "hist_feedback": tok["hist_feedback"], "hist_other": hist_tok - used,
        "test_names": tok["test_names"], "test_rest": test_tok - tok["test_names"],
        "history": hist_tok, "all": set(range(n)),
    }
    return {k: sorted(v) for k, v in out.items()}


# ------------------------------------------------------------------- running

def capture_all(runner, input_ids, layers):
    """Residual stream at every position for the given layers (kept on the GPU)."""
    import torch

    all_layers = decoder_layers(runner.model)
    store = {}
    handles = []
    for layer in layers:
        def hook(_m, _i, output, layer=layer):
            hidden = output[0] if isinstance(output, tuple) else output
            store[layer] = hidden[0].detach().clone()
        handles.append(all_layers[layer].register_forward_hook(hook))
    try:
        ids = torch.tensor([list(input_ids)], device=runner.model.device)
        with torch.inference_mode():
            runner.model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return store


def score(runner, messages, codes, prefix):
    s = runner.score_continuations(messages, [codes[x] for x in e1.SLOTS], prefix_ids=prefix)
    return sum(s[0]["token_logprobs"]) - sum(s[1]["token_logprobs"])


def run_jobs(runner, jobs: list[dict], config: dict) -> list[dict]:
    config = resolve_config(config)
    out = []
    for job in jobs:
        src = job["source"]
        messages = src["messages"]
        twin = swap_history_names(messages, src["names"])
        codes = {r["partner"]: r["supported_answer"] for r in src["test"]["retrievals"]}
        prefix = src["output"]["generated_token_ids"][:src["output"].get("answer_start") or 0]
        p_clean, p_twin = render_prompt(runner, messages), render_prompt(runner, twin)
        if len(p_clean["input_ids"]) != len(p_twin["input_ids"]):
            raise ValueError("twin prompt does not align with the original")
        diff = [i for i, (a, b) in enumerate(zip(p_clean["input_ids"], p_twin["input_ids"])) if a != b]
        reg = regions(p_clean, src)
        m_clean = score(runner, messages, codes, prefix)
        m_twin = score(runner, twin, codes, prefix)
        cf = capture_all(runner, p_twin["input_ids"], config["layers"])
        effects = []
        for layer in config["layers"]:
            for name in REGIONS:
                positions = reg[name]
                if not positions:
                    continue
                patches = {layer: {p: cf[layer][p] for p in positions}}
                with patch_residuals(runner, patches) as hook:
                    m = score(runner, messages, codes, prefix)
                effects.append({"layer": layer, "region": name, "n_positions": len(positions),
                                "margin": m, "hook_applications": hook.applied})
        del cf
        out.append({
            "trial_id": src["trial_id"], "seed": src["seed"], "level": src["level"],
            "names": src["names"], "test": {"presentation_order": src["test"]["presentation_order"]},
            "margin_clean": m_clean, "margin_twin": m_twin,
            "differing_positions": diff, "differing_in_hist_names": sorted(set(diff) - set(reg["hist_names"])) == [],
            "region_sizes": {k: len(v) for k, v in reg.items()},
            "region_tokens_example": {k: [runner.processor.tokenizer.convert_ids_to_tokens(
                p_clean["input_ids"][i]) for i in v[:6]] for k, v in reg.items()},
            "effects": effects,
        })
    return out
