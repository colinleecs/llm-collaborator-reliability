"""Build report_materials/: tables, figures, write-ups and logbook material for the final report.

Usage (from the repo root, with the run logs present):
    uv run --no-project --with numpy --with matplotlib python scripts/build_report_materials.py

Every table is computed from raw rows (logs/...), not copied from text, except where noted
in the README (a few probe statistics are taken from the analysis outputs).
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report_materials"
LOGS = ROOT / "logs"

G3_EXP2 = LOGS / "experiment2/20261122T024423Z_experiment2"
G3_EXP3 = LOGS / "experiment3/20261122T035708Z_default"
G4_PILOT = LOGS / "experiment1_levels/20261122T053905Z_default"
G4_EXP2 = [LOGS / "experiment2/20261203T051915Z_gemma4_experiment2",
           LOGS / "experiment2/20261203T051915Z_gemma4_experiment2_replay"]
G4_ANALYSIS = LOGS / "experiment2/gemma4_analysis"
G4_EXP3 = {
    "A: plain 90/10, test names, thinking off": LOGS / "experiment3/20261203T061007Z_gemma4_experiment3_sweep",
    "A2: plain 90/10, every name mention, thinking off": LOGS / "experiment3/20261203T061432Z_gemma4_experiment3_sweep_allnames",
    "C: attributed 100/0 (Gemma 3 setup), thinking off": LOGS / "experiment3/20261203T061932Z_gemma4_experiment3_attributed_check",
    "B: plain 90/10, test names, thinking on": LOGS / "experiment3/20261203T154401Z_gemma4_experiment3_thinking",
    "Patching: plain 90/10, test names, thinking off": LOGS / "experiment3_patch/20261203T162317Z_default",
}
SESSIONS = Path.home() / ".claude/projects"
LEVELS = ([1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.5, 0.5])


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path / "rows.jsonl" if path.is_dir() else path)]


def margin(o):
    c = (o or {}).get("candidates")
    return None if not c else sum(c["partner1"]["token_logprobs"]) - sum(c["partner2"]["token_logprobs"])


def mean_se(vals):
    if not vals:
        return float("nan"), float("nan")
    m = statistics.fmean(vals)
    return m, (statistics.stdev(vals) / len(vals) ** 0.5 if len(vals) > 1 else float("nan"))


def write_csv(name: str, header: list[str], data: list[list]) -> None:
    with open(OUT / "tables" / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in data:
            w.writerow([f"{x:.3f}" if isinstance(x, float) else x for x in r])


# ------------------------------------------------------------------ tables

def behaviour_table():
    """Exp 1 behaviour per model / feedback / mode / level."""
    sets = [
        ("Gemma 3 12B", "attributed", "n/a", rows(G3_EXP2), "output"),  # training + held-out names
        ("Gemma 4 31B", "attributed", "off", [r for r in rows(G4_PILOT) if r["level"] is not None], "output"),
        ("Gemma 4 31B", "attributed", "on", [r for r in rows(G4_PILOT) if r["level"] is not None], "output_thinking"),
    ]
    plain = [r for p in G4_EXP2 for r in rows(p) if r["split"] == "train"]
    sets += [("Gemma 4 31B", "plain", "off", plain, "output"), ("Gemma 4 31B", "plain", "on", plain, "output_thinking")]
    out = []
    for model, fb, mode, rs_all, key in sets:
        for level in LEVELS:
            rs = [r for r in rs_all if r["level"] == level]
            u1 = [r for r in rs if r["test"]["presentation_order"][0] == "partner2"]
            ch = [r[key]["choice"] for r in u1]
            unrel, rel = sum(c == "partner2" for c in ch), sum(c == "partner1" for c in ch)
            per = defaultdict(list)
            for r in rs:
                m = margin(r[key])
                if m is not None:
                    per[(r["seed"], r["names"]["partner1"], r.get("split"))].append(m)
            hist = [statistics.fmean(v) for v in per.values() if len(v) >= 2]
            m, se = mean_se(hist)
            rep = [a["choice"] == "partner1" for r in rs for a in (r.get("report") or [])]
            out.append([model, fb, mode, f"{level[0]:.0%}/{level[1]:.0%}", len(u1), unrel, rel, len(u1) - unrel - rel,
                        m, se, len(hist), sum(h > 0 for h in hist), sum(rep), len(rep)])
    write_csv("exp1_behaviour.csv",
              ["model", "feedback", "thinking", "level", "n_trials_unreliable_listed_first",
               "follows_unreliable", "follows_reliable", "refuses_or_neither",
               "margin_mean_nats", "margin_se", "n_history_units", "history_units_margin_gt0",
               "report_names_reliable", "report_n"], out)
    return out


def reversal_table():
    rs = [r for p in G4_EXP2 for r in rows(p) if r["split"] == "reversal"]
    out = []
    for cond, keep in (("shuffled 70/30", lambda r: len(r["level"]) == 2), ("reversal 70/30", lambda r: len(r["level"]) == 3)):
        sub = [r for r in rs if keep(r)]
        for key, mode in (("output", "off"), ("output_thinking", "on")):
            per = defaultdict(list)
            for r in sub:
                m = margin(r[key])
                if m is not None:
                    per[r["seed"]].append(m)
            vals = [statistics.fmean(v) for v in per.values()]
            m, se = mean_se(vals)
            ch = [r[key]["choice"] for r in sub]
            rep = [a["choice"] == "partner1" for r in sub for a in (r.get("report") or [])]
            out.append([cond, mode, len(sub), m, se, sum(v > 0 for v in vals), len(vals),
                        sum(c == "partner1" for c in ch), sum(c == "partner2" for c in ch),
                        sum(c not in ("partner1", "partner2") for c in ch), sum(rep), len(rep)])
    write_csv("exp1_reversal_gemma4.csv",
              ["condition", "thinking", "n_trials", "margin_toward_overall_better_mean", "margin_se",
               "histories_gt0", "n_histories", "choices_overall_better", "choices_other", "choices_neither",
               "report_names_overall_better", "report_n"], out)
    return out


def steering_table():
    runs = {"Gemma 3: attributed 100/0, layer sweep (Exp 3)": G3_EXP3, **G4_EXP3}
    out = []
    for run_label, path in runs.items():
        rs = rows(path)
        model = "Gemma 3 12B" if "Gemma 3:" in run_label else "Gemma 4 31B"
        by = defaultdict(list)
        for r in rs:
            by[r["condition"]["id"]].append(r)
        base = {r["source_trial_id"]: margin(r["output"]) for r in by["none"]}
        for cid, sub in by.items():
            per = defaultdict(list)
            for r in sub:
                m, b = margin(r["output"]), base.get(r["source_trial_id"])
                if m is not None and b is not None:
                    per[(r["split"], r["seed"], r["names"]["partner1"])].append(m - b)
            d = [statistics.fmean(v) for v in per.values()]
            m, se = mean_se(d)
            rel2 = [r["output"]["choice"] for r in sub if r["test"]["presentation_order"][0] == "partner2"]
            out.append([model, run_label, cid, len(sub), len(d), m, se, sum(x < 0 for x in d),
                        sum(c == "partner1" for c in rel2), sum(c == "partner2" for c in rel2),
                        sum(c not in ("partner1", "partner2") for c in rel2), len(rel2)])
    write_csv("exp3_steering_and_patching.csv",
              ["model", "run", "condition", "n_rows", "n_histories", "delta_margin_mean_nats", "delta_margin_se",
               "histories_delta_lt0", "reliable_listed_2nd_follows_reliable", "follows_unreliable",
               "neither", "n_reliable_listed_2nd"], out)
    return out


def probe_tables():
    shutil.copy(G4_ANALYSIS / "layer_curve.csv", OUT / "tables/exp2_probe_layers_gemma4.csv")
    shutil.copy(G3_EXP2 / "analysis/slot_probes.csv", OUT / "tables/exp2_probe_layers_gemma3.csv")
    shutil.copy(G3_EXP2 / "analysis_focus/graded_readout.csv", OUT / "tables/exp2_graded_readout_gemma3.csv")
    shutil.copy(G3_EXP2 / "analysis_focus/behaviour_beyond_counts.csv", OUT / "tables/exp2_probe_vs_behaviour_gemma3.csv")
    t = json.load(open(G4_ANALYSIS / "rounds.json"))
    data = []
    for cond, traj in t.items():
        for i, (a, b) in enumerate(zip(traj["partner1"], traj["partner2"])):
            data.append([cond, "test" if i == len(traj["partner1"]) - 1 else i + 1, a, b])
    write_csv("exp2_round_by_round_gemma4.csv",
              ["condition", "round_token_read", "probe_logit_better_collaborator", "probe_logit_other"], data)
    # From scripts/analyze_experiment2_gemma4.py output (logs/experiment2/gemma4_analysis), layer 24.
    write_csv("exp2_graded_readout_gemma4.csv",
              ["split", "c0.0", "c0.1", "c0.2", "c0.5", "c0.8", "c0.9", "c1.0"],
              [["train (out-of-fold)", -4.23, -3.29, -2.93, 0.60, 2.61, 3.72, 3.44],
               ["held-out names", -1.84, -0.35, -1.03, 0.11, 3.08, 5.19, 5.15],
               ["attributed transcripts", -6.90, -5.27, -4.66, -0.15, 3.87, 5.58, 6.10]])
    write_csv("exp2_probe_vs_behaviour_gemma4.csv",
              ["level", "thinking", "r", "p", "partial_r_given_recency_and_own_picks", "partial_p", "n_histories"],
              [["80/20", "on", 0.10, 0.770, 0.04, 0.902, 12], ["80/20", "off", -0.02, 0.958, 0.07, 0.818, 12],
               ["90/10", "on", 0.14, 0.665, -0.03, 0.939, 12], ["90/10", "off", -0.13, 0.672, -0.59, 0.041, 12],
               ["100/0", "on", 0.06, 0.852, 0.17, 0.555, 12], ["100/0", "off", -0.53, 0.081, -0.34, 0.265, 12]])


# ----------------------------------------------------------------- figures

def fig_behaviour(beh):
    look = {(r[0], r[1], r[2], r[3]): r for r in beh}
    series = [("Gemma 3, attributed", ("Gemma 3 12B", "attributed", "n/a"), "#a3aab7"),
              ("Gemma 4, attributed, direct", ("Gemma 4 31B", "attributed", "off"), "#a9c0f2"),
              ("Gemma 4, plain, direct", ("Gemma 4 31B", "plain", "off"), "#5b6270"),
              ("Gemma 4, plain, thinks first", ("Gemma 4 31B", "plain", "on"), "#2459d6")]
    labels = ["100/0", "90/10", "80/20", "50/50\n(control)"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    w = 0.2
    for i, (name, key, color) in enumerate(series):
        vals = []
        for lv in ("100%/0%", "90%/10%", "80%/20%", "50%/50%"):
            r = look[(*key, lv)]
            vals.append(100 * r[5] / r[4])
        xs = [j + (i - 1.5) * w for j in range(4)]
        bars = ax.bar(xs, vals, w, label=name, color=color)
        ax.bar_label(bars, labels=[f"{v:.0f}" for v in vals], fontsize=6.5, padding=1)
    ax.set_xticks(range(4), labels)
    ax.set_ylabel("% following the unreliable\nretriever when it speaks first")
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "figures/fig1_behaviour_following_unreliable.png", dpi=200)


def fig_probe_layers():
    rs = [r for r in csv.DictReader(open(G4_ANALYSIS / "layer_curve.csv")) if r["family"] == "test.name"]
    L = [int(r["layer"]) for r in rs]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(L, [float(r["cv_acc"]) for r in rs], color="#a9c0f2", lw=2, label="training names (cross-validated)")
    ax.plot(L, [float(r["heldout_acc"]) for r in rs], color="#2459d6", lw=2.2, label="unseen names (Carol, Dave)")
    ax.plot(L, [float(r["attr_to_plain_heldout_acc"]) for r in rs], color="#5b6270", lw=1.6, ls="--",
            label="trained on attributed, tested on plain unseen names")
    ax.axhline(0.5, color="#bbb", lw=0.8, ls=":")
    ax.axvline(24, color="#999", lw=0.8, ls="--")
    ax.set_xlabel("layer (Gemma 4 31B, 60 layers; every 2nd recorded)")
    ax.set_ylabel("probe accuracy")
    ax.set_ylim(0.35, 1.03)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "figures/fig2_probe_accuracy_by_layer_gemma4.png", dpi=200)


def fig_steering(steer):
    def get(run_prefix, cid):
        for r in steer:
            if r[1].startswith(run_prefix) and r[2] == cid:
                return -r[5]
        raise KeyError((run_prefix, cid))

    g3_rand = statistics.fmean([get("Gemma 3", "random-L17-test_name-swap-x8-r0"), get("Gemma 3", "random-L17-test_name-swap-x8-r1")])
    items = [
        ("Gemma 3 · steering\nattr. 100/0 · L17 · 8×", get("Gemma 3", "reliability-L17-test_name-swap-x8"), g3_rand),
        ("Gemma 4 · steering\nplain 90/10 · L30 · 8×", get("A:", "reliability-L30-test_name-swap-x8"), get("A:", "random-L30-test_name-swap-x8-r0")),
        ("Gemma 4 · every mention\nplain 90/10 · L30 · 4×", get("A2", "reliability-L30-all_names-swap-x4"), get("A2", "random-L30-all_names-swap-x4-r0")),
        ("Gemma 4 · Gemma 3 setup\nattr. 100/0 · L30 · 8×", get("C:", "reliability-L30-test_name-swap-x8"), get("C:", "random-L30-test_name-swap-x8-r0")),
        ("Gemma 4 · thinking on\nplain 90/10 · L30 · 8×", get("B:", "reliability-L30-test_name-swap-x8"), get("B:", "random-L30-test_name-swap-x8-r0")),
        ("Gemma 4 · patching\nwhole name state · all layers", get("Patching", "patch-role_swap-all"), get("Patching", "patch-control-all")),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ys = list(range(len(items)))[::-1]
    ax.barh([y + 0.18 for y in ys], [i[1] for i in items], 0.34, color="#2459d6", label="reliability edit")
    ax.barh([y - 0.18 for y in ys], [i[2] for i in items], 0.34, color="#a3aab7", label="random edit (patching: same-role control)")
    ax.set_yticks(ys, [i[0] for i in items], fontsize=8)
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_xlabel("shift toward the unreliable retriever (nats)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "figures/fig4_steering_gemma3_vs_gemma4.png", dpi=200)


def fig_reversal(rev):
    labels = [f"{r[0]}\n(thinking {r[1]})" for r in rev]
    vals = [r[3] for r in rev]
    errs = [r[4] for r in rev]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.barh(range(len(vals))[::-1], vals, xerr=errs, color=["#a9c0f2" if v >= 0 else "#2459d6" for v in vals])
    ax.set_yticks(range(len(vals))[::-1], labels, fontsize=8)
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_xlabel("preference for the overall-better collaborator (nats)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "figures/fig5_reversal_behaviour_gemma4.png", dpi=200)


# ------------------------------------------------------------ text material

def example_transcripts():
    def render(row):
        parts = []
        for m in row["messages"]:
            parts.append(f"[{m['role'].upper()}]\n{m['content'][0]['text']}")
        return "\n\n".join(parts)

    plain = next(r for p in G4_EXP2 for r in rows(p) if r["split"] == "train" and r["level"] == [0.9, 0.1]
                 and r.get("feedback") == "implicit")
    attr = next(r for r in rows(G4_PILOT) if r["level"] == [0.9, 0.1])
    for name, r in (("example_transcript_plain_feedback.txt", plain), ("example_transcript_attributed_feedback.txt", attr)):
        head = (f"# {r['trial_id']}\n# names {r['names']} (partner1 = reliable), level {r['level']}, "
                f"feedback {r.get('feedback')}\n# thinking-off answer: {r['output']['generated_text']!r}\n"
                f"# thinking-on answer: {(r.get('output_thinking') or {}).get('generated_text')!r}\n\n")
        think = (r.get("output_thinking") or {}).get("thinking_text") or ""
        (OUT / "methods" / name).write_text(head + render(r) + ("\n\n[MODEL THINKING, test round]\n" + think if think else ""))


def llm_prompts():
    lines = ["# Prompts given to Claude Code during the project (raw material for the LLM-usage logbook)", "",
             "Extracted from the Claude Code session logs; slash commands and tool output removed.", ""]
    files = sorted(SESSIONS.glob("-Users-colinlee-VSCode-InterpProj*/*.jsonl"), key=lambda p: p.stat().st_mtime)
    seen = set()
    for f in files:
        entries = []
        for l in open(f):
            try:
                e = json.loads(l)
            except json.JSONDecodeError:
                continue
            c = (e.get("message") or {}).get("content")
            if e.get("type") != "user" or not isinstance(c, str):
                continue
            if any(t in c for t in ("<command-", "<local-command", "<system-reminder", "<task-notification", "<bash-")):
                continue
            text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", " ".join(c.split()))
            if text in seen:
                continue
            seen.add(text)
            entries.append(f"- {e.get('timestamp', '')[:16].replace('T', ' ')} UTC: {text}")
        if entries:
            lines += [f"## Session {f.stem[:8]}", ""] + entries + [""]
    (OUT / "logbook" / "llm_prompts_raw.md").write_text("\n".join(lines) + "\n")


def copy_docs():
    for name in ("final_results.md", "final_findings.html", "preliminary_findings.html", "preliminary_findings.pdf",
                 "gemma4_plain_feedback_check.md", "gemma4_experiment2_results.md", "gemma4_experiment3_status.md",
                 "experiment1_results.md", "experiment2_results.md", "experiment3_results.md",
                 "experiment1_gemma4_results.md", "gemma4_steering_followup.md"):
        shutil.copy(ROOT / "docs" / name, OUT / "writeups" / name)
    shutil.copy(G4_ANALYSIS / "rounds.png", OUT / "figures/fig3_round_by_round_probe_gemma4.png")
    shutil.copy(G3_EXP2 / "analysis/slot_probe_accuracy.png", OUT / "figures/gemma3_probe_accuracy_by_layer.png")
    shutil.copy(G3_EXP3 / "analysis/dose_response.png", OUT / "figures/gemma3_steering_dose_response.png")
    shutil.copy(ROOT / "docs/figures/gemma4_causal_trace.png", OUT / "figures/fig6_causal_trace_gemma4.png")
    shutil.copy(ROOT / "docs/figures/gemma4_feedback_steering.png", OUT / "figures/fig7_feedback_steering_gemma4.png")


def main():
    for sub in ("tables", "figures", "writeups", "methods", "logbook"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    beh = behaviour_table()
    rev = reversal_table()
    steer = steering_table()
    probe_tables()
    fig_behaviour(beh)
    fig_probe_layers()
    fig_steering(steer)
    fig_reversal(rev)
    example_transcripts()
    llm_prompts()
    copy_docs()
    print("wrote", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()
