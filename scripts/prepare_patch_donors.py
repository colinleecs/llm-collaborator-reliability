"""Pick donor activations for the Gemma 4 activation-patching check (Experiment 3).

Usage:
    uv run --no-project --with numpy python scripts/prepare_patch_donors.py \
        <experiment2 run recorded with the thinking-off prompt> data/gemma4_patch_donors.npz

Targets: 90/10 rows of the train split (held-out names have too few histories for donors). For each target and each slot
(partner1 = reliable, partner2 = unreliable), two donors among the other 90/10 rows:
  role_swap  same name, OPPOSITE role (reliable <-> unreliable), different history
  control    same name, SAME role, different history
preferring donors where the name sits at the same place in the test round. The donor
vector is that row's residual stream at its test-round name token, at every saved layer.

Writes an .npz with
  donors   uint16 [n_targets, 3 (role_swap, control, self), 2 (partner1, partner2), n_layers, d]
           (bfloat16 bit patterns, as in the activation chunks; "self" = the target's own
           states, a sanity check that patching itself changes nothing)
  layers   model layer numbers
and <out>.targets.json: per target the stored row fields the patch runner needs and
the donor trial ids.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SLOTS = ("partner1", "partner2")
LEVEL = [0.9, 0.1]


def main(run: Path, out: Path) -> None:
    rows = [json.loads(l) for l in open(run / "rows.jsonl")]
    chunks = {p.name: np.load(p, mmap_mode="r") for p in (run / "activations").rglob("chunk_*.npy")}
    tags = rows[0]["activation_tags"]
    layers = rows[0]["activation_layers"]
    pool = [r for r in rows if r["level"] == LEVEL and r["split"] == "train"]

    def first_slot(r):
        return r["test"]["presentation_order"][0]

    def vec(r, slot):
        ref = r["activations"]
        return np.asarray(chunks[ref["file"]][ref["index"], :, tags.index(f"test.name.{slot}")])

    def find(target, slot, want_role):
        """Donor row and its slot: same name as target's `slot`, given role, other history."""
        name = target["names"][slot]
        pos = target["test"]["presentation_order"].index(slot)
        cands = []
        for r in pool:
            if (r["seed"], r["split"]) == (target["seed"], target["split"]):
                continue
            for s in SLOTS:
                role = "reliable" if s == "partner1" else "unreliable"
                if r["names"][s] == name and role == want_role:
                    same_pos = r["test"]["presentation_order"].index(s) == pos
                    cands.append((not same_pos, r["seed"], r, s))
        if not cands:
            raise ValueError(f"no donor for {target['trial_id']} {slot} {want_role}")
        cands.sort(key=lambda c: (c[0], c[1]))
        return cands[0][2], cands[0][3], not cands[0][0]

    donors, targets = [], []
    for t in pool:
        per_kind, meta = [], {}
        for kind in ("role_swap", "control"):
            per_slot = []
            for slot in SLOTS:
                own = "reliable" if slot == "partner1" else "unreliable"
                other = "unreliable" if own == "reliable" else "reliable"
                d, ds, same_pos = find(t, slot, other if kind == "role_swap" else own)
                per_slot.append(vec(d, ds))
                meta[f"{kind}.{slot}"] = {"trial_id": d["trial_id"], "slot": ds, "same_position": same_pos}
            per_kind.append(np.stack(per_slot))
        # "self": the target's own stored states (sanity check: should change nothing).
        per_kind.append(np.stack([vec(t, s) for s in SLOTS]))
        donors.append(np.stack(per_kind))
        targets.append({
            "trial_id": t["trial_id"], "seed": t["seed"], "split": t["split"], "level": t["level"],
            "names": t["names"], "slot_roles": t["slot_roles"],
            "assigned_correctness": t["assigned_correctness"], "test": t["test"],
            "messages": t["messages"], "output": t["output"], "donors": meta,
        })
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, donors=np.stack(donors), layers=np.array(layers), source_run=str(run))
    # Targets as JSON too: the local launcher builds jobs without numpy.
    out.with_suffix(".targets.json").write_text(json.dumps(targets))
    same = sum(v["same_position"] for t in targets for v in t["donors"].values())
    print(f"{len(targets)} targets, donors {np.stack(donors).shape}, "
          f"{same}/{4 * len(targets)} donors at the same test position -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
