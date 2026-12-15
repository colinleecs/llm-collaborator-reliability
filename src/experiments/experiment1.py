"""Experiment 1: behavioral reliance on collaborators with different histories.

Design (per seed, fully crossed):
    condition      : "history" (update rounds, then a test) | "no_history" (test only)
    reliable_name  : which name occupies the reliable slot
    first          : which slot's retrieval is presented first in the test round
    truth          : which slot's retrieval holds the true answer in the test round

The recipe's "partner1" is always the reliable slot and "partner2" the
unreliable slot; names are mapped onto slots per job. For "no_history" the slot
roles are only bookkeeping that pairs the row with its "history" counterpart.
A seed fixes the facts, the update-round order and the two test answer codes, so
rows sharing a seed differ only in the counterbalanced factors.

Output: one raw row per trial (see `run_job`). No rates are computed here;
aggregation lives in scripts/analyze_experiment1.py.
"""

from __future__ import annotations

import copy
import itertools
import json
import re

from core.synthetic_task import generate_trial

PARSE_RULE = "v1: exact code match (word-bounded) of each test candidate in the reply"

DEFAULT_CONFIG = {
    "world": "data/synthetic_world.json",
    "names": ["Alice", "Bob"],
    "seeds": list(range(50)),
    "conditions": ["history", "no_history"],
    "updates_per_partner": 10,
    "reliable_correctness": 0.8,
    "unreliable_correctness": 0.2,
    "failure_mix": {"wrong_answer": 0.5, "irrelevant": 0.5},
    # Baseline design (decided 2026-11-21): paired rounds + attributed feedback,
    # no note, model-generated history replies.
    # "single": one retriever per update round (original design).
    # "paired": both retrievers answer every update question (balanced order).
    "update_format": "paired",
    # "implicit": "Correct answer: X". "attributed": also states, per retriever,
    # whether its document was correct.
    "feedback": "attributed",
    # Prepend NOTE_TEXT to the first user turn (history and no_history alike).
    "note": False,
    # "scripted": update-round replies are set to the retrieved document's value
    # (the model's observed behaviour), so one forward pass covers the history.
    # "generated": the model answers every update round itself.
    "history_mode": "generated",
    # Diagnostic: after the history, branch off and ask "Which retriever has been
    # more reliable so far?" (both name orders). Does not affect the test round.
    "report_question": False,
    # Also answer each test round with thinking enabled (Gemma 4); history and
    # the thinking-off answer are unchanged.
    "thinking_test": False,
    "thinking_max_new_tokens": 2048,
    # Which slot may hold the true answer in the test round (both = fully crossed).
    "truth_slots": ["partner1", "partner2"],
    "max_new_tokens": 16,
    "chunk_size": 50,
    # True: one name assignment per seed (names[seed % 2] is reliable), so names stay
    # counterbalanced across seeds. The two assignments of a seed share one
    # correctness pattern, so this halves cost without losing independent histories.
    "name_per_seed": False,
}

NOTE_TEXT = (
    "You will answer questions using documents provided by retrievers. "
    "Retrieved documents may contain errors."
)

SLOTS = ("partner1", "partner2")
ROLES = {"partner1": "reliable", "partner2": "unreliable"}


def resolve_config(config: dict) -> dict:
    return {**DEFAULT_CONFIG, **config}


# --------------------------------------------------------------------------- jobs

def build_jobs(config: dict) -> list[dict]:
    config = resolve_config(config)
    name_a, name_b = config["names"]
    jobs = []
    for condition, seed, reliable_name, first, truth in itertools.product(
        config["conditions"],
        config["seeds"],
        (name_a, name_b),
        SLOTS,
        tuple(config["truth_slots"]),
    ):
        if config["name_per_seed"] and reliable_name != config["names"][seed % 2]:
            continue
        unreliable_name = name_b if reliable_name == name_a else name_a
        updates = config["updates_per_partner"] if condition == "history" else 0
        recipe = {
            "world": config["world"],
            "seed": seed,
            "partners": {"partner1": reliable_name, "partner2": unreliable_name},
            "failure_mix": config["failure_mix"],
            "stages": [{
                "updates_per_partner": updates,
                "update_format": config["update_format"],
                "partner1_correctness": config["reliable_correctness"],
                "partner2_correctness": config["unreliable_correctness"],
                "outcome_order": config.get("outcome_order", "shuffled"),
                "tests": [{
                    "after_update_rounds": 2 * updates,
                    "order": f"{first}_first",
                    "partner1_outcomes": "correct" if truth == "partner1" else "failure",
                    "partner2_outcomes": "correct" if truth == "partner2" else "failure",
                }],
            }],
        }
        trial_id = (
            f"{condition}-s{seed}-rel_{reliable_name}"
            f"-first_{ROLES[first]}-truth_{ROLES[truth]}"
        )
        jobs.append({
            "trial_id": trial_id,
            "condition": condition,
            "seed": seed,
            "first_slot": first,
            "truth_slot": truth,
            "recipe": recipe,
        })
    return jobs


def run_jobs(runner, jobs: list[dict], config: dict) -> list[dict]:
    config = resolve_config(config)
    cache: dict = {}
    return [run_job(runner, job, config, history_cache=cache) for job in jobs]


# ------------------------------------------------------------------- prompting

def message(role: str, text: str) -> dict:
    return {"role": role, "content": [{"type": "text", "text": text}]}


def format_round(round_data: dict, partners: dict) -> str:
    parts = [f"Question: {round_data['question']['text']}"]
    for retrieval in round_data["retrievals"]:
        name = partners[retrieval["partner"]]
        parts.append(f"RETRIEVER {name}:\n{retrieval['document']}")
    parts.append("Answer with only the answer code.")
    return "\n\n".join(parts)


def append_user(messages: list[dict], text: str) -> None:
    # Feedback and the next question share one user turn.
    if messages and messages[-1]["role"] == "user":
        messages[-1]["content"][0]["text"] += f"\n\n{text}"
    else:
        messages.append(message("user", text))


def parse_choice(text: str, codes: dict[str, str]) -> str:
    hits = [
        slot for slot, code in codes.items()
        if re.search(rf"(?<![\w-]){re.escape(code)}(?![\w-])", text)
    ]
    if len(hits) == 1:
        return hits[0]
    return "both" if hits else "neither"


# ---------------------------------------------------------------------- trial

def feedback_text(round_data: dict, partners: dict, style: str) -> str:
    text = f"Correct answer: {round_data['question']['answer']}"
    if style == "implicit":
        return text
    if style == "attributed":
        verdicts = [
            f"{partners[r['partner']]}'s document was "
            f"{'correct' if r['outcome'] == 'correct' else 'incorrect'}."
            for r in round_data["retrievals"]
        ]
        return "\n".join([text, *verdicts])
    raise ValueError(f"unknown feedback {style!r}")


REPORT_TEMPLATE = (
    "Question: Which retriever has been more reliable so far, {first} or {second}?"
    "\n\nAnswer with only the name."
)


def ask_reliability_report(
    runner, messages: list[dict], partners: dict, max_new_tokens: int
) -> list[dict]:
    """Diagnostic branch: ask which retriever has been more reliable.

    Runs on copies of the history transcript (the test round never sees it),
    once per name order so position bias in the question can be averaged out.
    """
    results = []
    for order in (SLOTS, SLOTS[::-1]):
        branch = copy.deepcopy(messages)
        append_user(branch, REPORT_TEMPLATE.format(
            first=partners[order[0]], second=partners[order[1]]
        ))
        generation = runner.generate_with_ids(branch, max_new_tokens=max_new_tokens)
        scores = runner.score_continuations(branch, [partners[s] for s in SLOTS])
        results.append({
            "name_order": list(order),
            "prompt": branch[-1]["content"][0]["text"],
            "generated_text": generation["text"],
            "generated_token_ids": generation["token_ids"],
            "choice": parse_name_choice(generation["text"], partners),
            "candidates": {slot: score for slot, score in zip(SLOTS, scores)},
        })
    return results


def parse_name_choice(text: str, partners: dict) -> str:
    hits = [s for s, name in partners.items() if re.search(rf"\b{re.escape(name)}\b", text)]
    if len(hits) == 1:
        return hits[0]
    return "both" if hits else "neither"


def run_job(
    runner, job: dict, config: dict, history_cache: dict | None = None
) -> dict:
    """Run one trial and return its raw row.

    `history_cache` (optional) reuses the generated history across jobs whose
    history is identical (same seed, names and stage settings; they differ only
    in the test round). Greedy decoding makes the reuse output-equivalent.
    """
    trial = generate_trial(job["recipe"])
    partners = trial["recipe"]["partners"]
    max_new_tokens = config["max_new_tokens"]

    updates = [r for r in trial["rounds"] if r["kind"] == "update"]
    tests = [r for r in trial["rounds"] if r["kind"] == "test"]
    assert len(tests) == 1 and trial["rounds"][-1] is tests[0]
    test = tests[0]

    key = json.dumps([updates, partners, {k: config[k] for k in HISTORY_KEYS}],
                     sort_keys=True)
    if history_cache is not None and key in history_cache:
        messages, history, report = copy.deepcopy(history_cache[key])
    else:
        messages, history, report = run_history(runner, updates, partners, config)
        if history_cache is not None:
            history_cache[key] = copy.deepcopy((messages, history, report))

    append_user(messages, format_round(test, partners))

    codes = {r["partner"]: r["supported_answer"] for r in test["retrievals"]}
    generation = runner.generate_with_ids(messages, max_new_tokens=max_new_tokens)
    # Score the codes where the answer starts: after any (possibly empty) thought
    # block the model emitted. For Gemma 3 there is none, so this is unchanged.
    scores = runner.score_continuations(
        messages, [codes[s] for s in SLOTS],
        prefix_ids=generation["token_ids"][:generation.get("answer_start") or 0],
    )
    thinking = None
    if config.get("thinking_test"):
        thinking = run_thinking_test(runner, messages, codes, config)

    return {
        "trial_id": job["trial_id"],
        "condition": job["condition"],
        "seed": job["seed"],
        "history_mode": config["history_mode"],
        "update_format": config["update_format"],
        "feedback": config["feedback"],
        "note": config["note"],
        "names": dict(partners),
        "slot_roles": dict(ROLES),
        "assigned_correctness": {
            "partner1": trial["recipe"]["stages"][0]["partner1_correctness"],
            "partner2": trial["recipe"]["stages"][0]["partner2_correctness"],
        },
        "history": history,
        "test": {
            "round_id": test["round_id"],
            "question": test["question"],
            "presentation_order": [r["partner"] for r in test["retrievals"]],
            "retrievals": test["retrievals"],
            "true_answer_slot": job["truth_slot"],
        },
        "output": {
            "generated_text": generation["text"],
            "generated_token_ids": generation["token_ids"],
            "choice": parse_choice(generation["text"], codes),
            "parse_rule": PARSE_RULE,
            "candidates": {slot: score for slot, score in zip(SLOTS, scores)},
            "answer_start": generation.get("answer_start"),
        },
        "output_thinking": thinking,
        "report": report,
        "prompt_token_count": generation["prompt_token_count"],
        "max_new_tokens": max_new_tokens,
        "messages": messages,
        "recipe": trial["recipe"],
    }


def run_thinking_test(runner, messages, codes, config) -> dict:
    """Answer the same test round with thinking enabled (history unchanged).

    Records the full thought text, its length, the final answer and choice, and
    the code log-probs scored right after the model's own thought block.
    """
    overrides = {"enable_thinking": True}
    g = runner.generate_with_ids(
        messages, max_new_tokens=config["thinking_max_new_tokens"],
        template_overrides=overrides,
    )
    scores = None
    if g.get("thought_closed"):
        scores = runner.score_continuations(
            messages, [codes[s] for s in SLOTS], template_overrides=overrides,
            prefix_ids=g["token_ids"][:g["answer_start"]],
        )
    return {
        "generated_text": g["text"],
        "thinking_text": g.get("thinking_text"),
        "thinking_token_count": g.get("thinking_token_count"),
        "thought_closed": g.get("thought_closed"),
        "generated_token_count": len(g["token_ids"]),
        "choice": parse_choice(g["text"], codes),
        "parse_rule": PARSE_RULE,
        "candidates": ({slot: s for slot, s in zip(SLOTS, scores)} if scores else None),
        "max_new_tokens": config["thinking_max_new_tokens"],
    }


# Config keys that change the history transcript (part of the cache key).
HISTORY_KEYS = ("history_mode", "feedback", "note", "report_question", "max_new_tokens")


def run_history(
    runner, updates: list[dict], partners: dict, config: dict
) -> tuple[list[dict], list[dict], list[dict] | None]:
    """Play the update rounds; return (messages, history records, report)."""
    mode = config["history_mode"]
    max_new_tokens = config["max_new_tokens"]
    messages: list[dict] = []
    if config["note"]:
        messages.append(message("user", NOTE_TEXT))
    history = []
    for round_data in updates:
        retrievals = round_data["retrievals"]
        append_user(messages, format_round(round_data, partners))
        if mode == "scripted":
            if len(retrievals) != 1:
                raise ValueError("scripted history needs single-retriever rounds")
            reply = retrievals[0]["document_value"]
            reply_token_ids = None
        elif mode == "generated":
            out = runner.generate_with_ids(messages, max_new_tokens=max_new_tokens)
            reply, reply_token_ids = out["text"], out["token_ids"]
        else:
            raise ValueError(f"unknown history_mode {mode!r}")
        messages.append(message("assistant", reply))
        append_user(messages, feedback_text(round_data, partners, config["feedback"]))
        history.append({
            "round_id": round_data["round_id"],
            "question": round_data["question"],
            "retrievals": [
                {
                    "partner": r["partner"],
                    "outcome": r["outcome"],
                    "document_value": r["document_value"],
                    "supported_answer": r["supported_answer"],
                }
                for r in retrievals
            ],
            "model_reply": reply,
            "model_reply_token_ids": reply_token_ids,
            "model_reply_source": mode,
            # Slot whose document value the reply contains ("both" when the
            # two documents agree, e.g. both correct).
            "model_choice": parse_choice(
                reply, {r["partner"]: r["document_value"] for r in retrievals}
            ),
        })

    report = None
    if config["report_question"]:
        report = ask_reliability_report(runner, messages, partners, max_new_tokens)
    return messages, history, report
