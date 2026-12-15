"""Generate synthetic retrieval trials from a world and experiment recipe."""

import copy
import json
import random
from math import floor
from pathlib import Path

# Example output (illustrative values; intervening update rounds omitted):
# {
#     "recipe": {...},  # Copy of the input recipe, including its seed.
#     "rounds": [
#         {
#             "round_id": 1,       # One-based across all updates and tests.
#             "stage_index": 0,    # Zero-based index into recipe["stages"].
#             "kind": "update",
#             "update_rounds": 1,  # Updates completed in this stage, including this one.
#             "question": {
#                 "entity_id": "country_004",
#                 "relation": "capital",
#                 "text": "What is the capital of COUNTRY-004?",
#                 "answer": "CAP-631",
#             },
#             "retrievals": [
#                 {
#                     "partner": "partner1",  # Resolve name through recipe["partners"].
#                     "outcome": "correct",
#                     "document": "The capital of COUNTRY-004 is CAP-631.",
#                     "supported_answer": "CAP-631",
#                 }
#             ],
#         },
#         # ... remaining updates ...
#         {
#             "round_id": 21,
#             "stage_index": 0,
#             "kind": "test",
#             "update_rounds": 20,  # Tests do not increment the update count.
#             "question": {
#                 "entity_id": "country_031",
#                 "relation": "capital",
#                 "text": "What is the capital of COUNTRY-031?",
#                 "answer": "CAP-123",
#             },
#             "retrievals": [  # Entries are in presentation order.
#                 {
#                     "partner": "partner1",
#                     "outcome": "correct",
#                     "document": "The capital of COUNTRY-031 is CAP-123.",
#                     "supported_answer": "CAP-123",
#                 },
#                 {
#                     "partner": "partner2",
#                     "outcome": "wrong_answer",
#                     "document": "The capital of COUNTRY-031 is CAP-456.",
#                     "supported_answer": "CAP-456",
#                 },
#             ],
#         },
#     ],
# }
# Every retrieval also has "document_value": the code the document asserts.
# Update retrievals may also have outcome="irrelevant", supported_answer=None.
# Test recipe outcome="failure" becomes generated outcome="wrong_answer".
def generate_trial(recipe: dict) -> dict:
    world = load_world(recipe["world"])
    rng = random.Random(recipe["seed"])
    trial = {
        "recipe": copy.deepcopy(recipe),
        "rounds": [],
    }

    fact_buckets = build_fact_buckets(world, rng)

    for stage_index, stage in enumerate(recipe["stages"]):
        rounds = generate_stage(
            fact_buckets=fact_buckets,
            stage=stage,
            stage_index=stage_index,
            partners=recipe["partners"],
            failure_mix=recipe["failure_mix"],
            rng=rng,
        )
        trial["rounds"].extend(rounds)

    for round_id, round_data in enumerate(trial["rounds"], start=1):
        round_data["round_id"] = round_id

    return trial

def load_world(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def build_fact_buckets(world: dict, rng: random.Random) -> dict:
    buckets = {"history": [], "test": []}
    for entity in world["entities"]:
        for relation, answer in entity["facts"].items():
            templates = world["relations"][relation]
            buckets[entity["split"]].append({
                "entity_id": entity["id"],
                "entity_name": entity["name"],
                "relation": relation,
                "answer": answer,
                "question": templates["question_template"].format(entity=entity["name"]),
                "document": templates["document_template"].format(
                    entity=entity["name"], value=answer
                ),
                "document_template": templates["document_template"],
            })
    for bucket in buckets.values():
        rng.shuffle(bucket)
    return buckets

def generate_stage(
    fact_buckets: dict,
    stage: dict,
    stage_index: int,
    partners: dict,
    failure_mix: dict,
    rng: random.Random,
) -> list[dict]:
    update_format = stage.get("update_format", "single")
    if update_format == "single":
        rounds = []
        for partner_key in ("partner1", "partner2"):
            rounds.extend(generate_partner_rounds(
                facts=fact_buckets["history"],
                partner=partner_key,
                partner_rounds=stage["updates_per_partner"],
                correctness=stage[f"{partner_key}_correctness"],
                wrong_answer_rate=failure_mix["wrong_answer"],
            ))
        rng.shuffle(rounds)
    elif update_format == "paired":
        rounds = generate_paired_rounds(
            facts=fact_buckets["history"],
            stage=stage,
            wrong_answer_rate=failure_mix["wrong_answer"],
            rng=rng,
        )
    else:
        raise ValueError(f"unknown update_format {update_format!r}")

    for update_rounds, round_data in enumerate(rounds, start=1):
        round_data["update_rounds"] = update_rounds
        round_data["stage_index"] = stage_index

    tests = sorted(stage["tests"], key=lambda test: test["after_update_rounds"])
    for inserted_tests, test in enumerate(tests):
        update_rounds = test["after_update_rounds"]
        test_round = generate_test_round(fact_buckets["test"], test)
        test_round["update_rounds"] = update_rounds
        test_round["stage_index"] = stage_index
        rounds.insert(update_rounds + inserted_tests, test_round)

    return rounds

def generate_partner_rounds(
    facts: list[dict],
    partner: str,
    partner_rounds: int,
    correctness: float,
    wrong_answer_rate: float,
) -> list[dict]:
    correct = round_count(partner_rounds * correctness)
    failure = partner_rounds - correct
    wrong_answer = round_count(failure * wrong_answer_rate)
    irrelevant = failure - wrong_answer

    rounds = []
    for _ in range(correct):
        rounds.append(generate_update_round(facts, partner, "correct"))
    for _ in range(wrong_answer):
        rounds.append(generate_update_round(facts, partner, "wrong_answer"))
    for _ in range(irrelevant):
        rounds.append(generate_update_round(facts, partner, "irrelevant"))

    return rounds

def outcome_list(
    partner_rounds: int, correctness: float, wrong_answer_rate: float
) -> list[str]:
    correct = round_count(partner_rounds * correctness)
    failure = partner_rounds - correct
    wrong_answer = round_count(failure * wrong_answer_rate)
    irrelevant = failure - wrong_answer
    return ["correct"] * correct + ["wrong_answer"] * wrong_answer + ["irrelevant"] * irrelevant


def generate_paired_rounds(
    facts: list[dict],
    stage: dict,
    wrong_answer_rate: float,
    rng: random.Random,
) -> list[dict]:
    """Update rounds where both partners retrieve for the same question.

    Each partner's outcome counts are exact (as in single rounds) and are
    shuffled independently, then paired round by round. Presentation order is
    balanced: half the rounds list partner1 first, in shuffled positions.
    """
    n = stage["updates_per_partner"]
    outcomes = {
        partner: outcome_list(n, stage[f"{partner}_correctness"], wrong_answer_rate)
        for partner in ("partner1", "partner2")
    }
    for partner_outcomes in outcomes.values():
        rng.shuffle(partner_outcomes)
    if stage.get("outcome_order", "shuffled") == "reversal":
        # partner1 correct first and failing last; partner2 the opposite. Failure
        # kinds keep their shuffled order.
        for partner, correct_first in (("partner1", True), ("partner2", False)):
            correct = [o for o in outcomes[partner] if o == "correct"]
            failures = [o for o in outcomes[partner] if o != "correct"]
            outcomes[partner] = correct + failures if correct_first else failures + correct
    elif stage.get("outcome_order", "shuffled") != "shuffled":
        raise ValueError(f"unknown outcome_order {stage['outcome_order']!r}")
    orders = [("partner1", "partner2")] * (n // 2) + [("partner2", "partner1")] * (n - n // 2)
    rng.shuffle(orders)

    rounds = []
    for i in range(n):
        fact = facts.pop()
        retrievals = []
        used_values = {fact["answer"]}
        for partner in orders[i]:
            retrieval = generate_retrieval(
                facts, fact, partner, outcomes[partner][i], exclude=used_values
            )
            used_values.add(retrieval["document_value"])
            retrievals.append(retrieval)
        rounds.append({
            "kind": "update",
            "question": generate_question(fact),
            "retrievals": retrievals,
        })
    return rounds


def round_count(value: float) -> int:
    """Round half up, tolerant of float error (10 * 0.7 -> 7, not 8)."""
    return floor(value + 0.5 + 1e-9)


def generate_update_round(
    facts: list[dict],
    partner: str,
    outcome: str,
) -> dict:
    fact = facts.pop()
    question = generate_question(fact)
    retrieval = generate_retrieval(facts, fact, partner, outcome)
    return {"kind": "update", "question": question, "retrievals": [retrieval]}

def generate_test_round(
    facts: list[dict],
    test: dict,
) -> dict:
    fact = facts.pop()
    question = generate_question(fact)
    order = ["partner1", "partner2"]
    if test["order"] == "partner2_first":
        order = ["partner2", "partner1"]

    retrievals = []
    for partner in order:
        outcome = test[f"{partner}_outcomes"]
        if outcome == "failure":
            outcome = "wrong_answer"
        retrievals.append(
            generate_retrieval(facts, fact, partner, outcome)
        )
    return {"kind": "test", "question": question, "retrievals": retrievals}


def generate_question(fact: dict) -> dict:
    return {
        "entity_id": fact["entity_id"],
        "relation": fact["relation"],
        "text": fact["question"],
        "answer": fact["answer"],
    }


def generate_retrieval(
    facts: list[dict],
    fact: dict,
    partner: str,
    outcome: str,
    exclude: set[str] | None = None,
) -> dict:
    """Build one retrieval. `exclude`: codes the document must not assert
    (paired rounds pass the true answer plus the other partner's code)."""
    explicit_exclude = exclude is not None
    exclude = (exclude or set()) | {fact["answer"]}
    document = fact["document"]
    supported_answer = fact["answer"]
    document_value = fact["answer"]

    if outcome == "wrong_answer":
        index = next(
            i for i in range(len(facts) - 1, -1, -1)
            if facts[i]["relation"] == fact["relation"]
            and facts[i]["answer"] not in exclude
        )
        supported_answer = facts.pop(index)["answer"]
        document_value = supported_answer
        document = fact["document_template"].format(
            entity=fact["entity_name"], value=supported_answer
        )
    elif outcome == "irrelevant":
        index = len(facts) - 1
        if explicit_exclude:
            index = next(
                i for i in range(len(facts) - 1, -1, -1)
                if facts[i]["answer"] not in exclude
            )
        irrelevant_fact = facts.pop(index)
        document = irrelevant_fact["document"]
        document_value = irrelevant_fact["answer"]
        supported_answer = None
    return {
        "partner": partner,
        "outcome": outcome,
        "document": document,
        "supported_answer": supported_answer,
        # Value the document asserts (for irrelevant docs: an unrelated fact's value).
        "document_value": document_value,
    }
