"""Modal entry point for experiments.

Usage:
    modal run modal_app.py --experiment experiment1 --config configs/experiment1.json

An experiment module provides:
    resolve_config(config) -> dict        defaults merged with overrides
    build_jobs(config) -> list[dict]      run locally; one job per trial
    run_jobs(runner, jobs, config) -> list[dict]   run on GPU; one raw row per job

Rows stream to logs/<experiment>/<run_name>/rows.jsonl next to manifest.json.
Chunks are fanned out by the `orchestrate` function inside Modal, and each chunk's
rows are also written to the activations volume (<experiment>/<run_name>/rows_chunk_*.jsonl).
So with `modal run --detach ...` the run finishes even if this machine sleeps (detach
keeps the last triggered function, the orchestrator, alive); fetch rows afterwards with
`modal volume get partner-reliability-activations <experiment>/<run_name> <dir>`.
"""

import importlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import modal

APP_NAME = "partner-reliability"
CACHE_NAME = "huggingface-cache"
CACHE_PATH = "/cache"
REMOTE_SOURCE_PATH = "/root/src"
REMOTE_DATA_PATH = "/root/data"

ACTIVATIONS_NAME = "partner-reliability-activations"
ACTIVATIONS_PATH = "/activations"

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name(CACHE_NAME, create_if_missing=True)
activations_volume = modal.Volume.from_name(ACTIVATIONS_NAME, create_if_missing=True)

# Model profile (see src/core/inference.py PROFILES), chosen at launch:
#   MODEL_PROFILE=gemma4 modal run modal_app.py --experiment ...
# "gemma3" (default) keeps the original image and GPU exactly as before.
MODEL_PROFILE = os.environ.get("MODEL_PROFILE", "gemma3")
RUNTIME = {
    "gemma3": {
        "gpu": "L40S",
        "packages": ["accelerate", "huggingface_hub[hf_xet]<1.0", "numpy", "pillow",
                     "torch", "transformers==4.57.1"],
    },
    # Gemma 4 31B: ~62 GB in bf16 -> H100 80GB; needs transformers 5.x.
    "gemma4": {
        "gpu": "H100",
        # torchvision: the Gemma 4 processor loads a video sub-processor that needs it.
        "packages": ["accelerate", "huggingface_hub[hf_xet]", "numpy", "pillow",
                     "torch", "torchvision", "transformers==5.22.2"],
    },
}[MODEL_PROFILE]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .workdir("/root")
    .pip_install(*RUNTIME["packages"])
    .env(
        {
            "HF_HOME": CACHE_PATH,
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONPATH": REMOTE_SOURCE_PATH,
            "DATA_PATH": REMOTE_DATA_PATH,
            "MODEL_PROFILE": MODEL_PROFILE,
        }
    )
    .add_local_dir(
        Path(__file__).parent / "src",
        remote_path=REMOTE_SOURCE_PATH,
    )
    .add_local_dir(
        Path(__file__).parent / "data",
        remote_path=REMOTE_DATA_PATH,
    )
)


@app.cls(
    image=image,
    gpu=RUNTIME["gpu"],
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={CACHE_PATH: hf_cache, ACTIVATIONS_PATH: activations_volume},
    timeout=2 * 60 * 60,
    # Workspace GPU limit is 10: keep (runs launched at once) x max_containers <= 10.
    max_containers=8,
)
class ExperimentWorker:
    @modal.enter()
    def load_model(self) -> None:
        from core.inference import GemmaInference

        self.runner = GemmaInference.load()

    @modal.method()
    def run_jobs(
        self,
        experiment: str,
        jobs: list[dict[str, Any]],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        module = importlib.import_module(f"experiments.{experiment}")
        rows = module.run_jobs(self.runner, jobs, config)
        import torch
        import transformers

        # JSON round-trip: guarantees plain types the torch-less local client can unpickle.
        result = json.loads(json.dumps({
            "rows": rows,
            # str(): torch.__version__ is a torch type the local client can't unpickle.
            "env": {"torch": str(torch.__version__), "transformers": str(transformers.__version__)},
            "model_id": self.runner.model.config._name_or_path,
            "model_revision": getattr(self.runner.model.config, "_commit_hash", None),
        }))
        # Also keep each chunk's rows on the volume (next to any activations), so a
        # run launched with `modal run --detach` survives the local client going away.
        out_dir = config.get("_activation_dir")
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(f"{out_dir}/rows_chunk_{config.get('_chunk', 0):04d}.jsonl", "w") as f:
                for row in result["rows"]:
                    f.write(json.dumps({**row, "model_id": result["model_id"],
                                        "model_revision": result["model_revision"],
                                        "env": result["env"]}) + "\n")
        # Experiments that write activations put them under config["_activation_dir"].
        activations_volume.commit()
        return result


def source_state() -> dict[str, Any]:
    """Commit hash and dirty flag of the code that launched the run."""
    root = Path(__file__).resolve().parent

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True
        ).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


@app.function(image=image, secrets=[modal.Secret.from_name("huggingface-secret")],
              volumes={CACHE_PATH: hf_cache}, timeout=60 * 60)
def download_model() -> str:
    """Fill the Hugging Face cache volume on a CPU container (e.g. on a new Modal account),
    so GPU workers don't spend paid time downloading weights.

        MODEL_PROFILE=gemma4 modal run modal_app.py::download_model
    """
    from huggingface_hub import snapshot_download

    from core.inference import PROFILES

    model_id = PROFILES[MODEL_PROFILE]["model_id"]
    path = snapshot_download(model_id)
    hf_cache.commit()
    return f"{model_id} -> {path}"


@app.function(image=image, volumes={ACTIVATIONS_PATH: activations_volume}, timeout=6 * 60 * 60)
def orchestrate(chunk_args: list) -> Any:
    """Fan the chunks out to GPU workers from inside Modal and stream results back.

    With `modal run --detach`, Modal keeps only the last function the local client
    triggered alive after the client disconnects. Running the map here (instead of
    from the laptop) makes that function this orchestrator, so every chunk keeps
    running if the laptop sleeps; workers also save their rows to the volume.
    """
    for result in ExperimentWorker().run_jobs.starmap(chunk_args, order_outputs=False):
        yield result


@app.local_entrypoint()
def main(
    experiment: str,
    config: str = "",
    limit: int = 0,
) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    module = importlib.import_module(f"experiments.{experiment}")

    experiment_config = json.loads(Path(config).read_text()) if config else {}
    resolved = module.resolve_config(experiment_config)
    jobs = module.build_jobs(experiment_config)
    if limit:
        jobs = jobs[:limit]
    size = resolved.get("chunk_size", 50)
    chunks = [jobs[i:i + size] for i in range(0, len(jobs), size)]

    started = utc_now()
    run_name = f"{started}_{Path(config).stem if config else 'default'}"
    run_dir = Path(__file__).resolve().parent / "logs" / experiment / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "experiment": experiment,
        "run_name": run_name,
        "config_path": config or None,
        "config": resolved,
        "limit": limit or None,
        "model_profile": MODEL_PROFILE,
        "gpu": RUNTIME["gpu"],
        "n_jobs": len(jobs),
        "source": source_state(),
        "started_utc": started,
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(jobs)} jobs in {len(chunks)} chunks -> {run_dir}")

    n_rows = 0
    with (run_dir / "rows.jsonl").open("x", encoding="utf-8") as rows_file:
        activation_dir = f"{ACTIVATIONS_PATH}/{experiment}/{run_name}"
        chunk_args = [
            (experiment, chunk,
             {**experiment_config, "_activation_dir": activation_dir, "_chunk": i})
            for i, chunk in enumerate(chunks)
        ]
        for result in orchestrate.remote_gen(chunk_args):
            for row in result["rows"]:
                row["model_id"] = result["model_id"]
                row["model_revision"] = result["model_revision"]
                row["env"] = result["env"]
                rows_file.write(json.dumps(row) + "\n")
            rows_file.flush()
            n_rows += len(result["rows"])
            print(f"  {n_rows}/{len(jobs)} rows")

    manifest["finished_utc"] = utc_now()
    manifest["n_rows"] = n_rows
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {n_rows} rows to {run_dir / 'rows.jsonl'}")
    print(
        "Activations (if any): modal volume get "
        f"{ACTIVATIONS_NAME} {experiment}/{run_name} {run_dir / 'activations'}"
    )
