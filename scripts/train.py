#!/usr/bin/env python3
"""Run training on an existing Ray cluster and record training wall-clock time."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]


def checkpoint_export_complete(directory):
    """Require exported weights, including every shard named by an index."""
    try:
        for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            index = directory / index_name
            if index.exists():
                weight_map = json.loads(index.read_text())["weight_map"]
                if not isinstance(weight_map, dict) or not weight_map:
                    return False
                shards = {directory / name for name in weight_map.values()}
                return all(path.is_file() and path.stat().st_size > 0 for path in shards)
        return any(
            path.is_file() and path.stat().st_size > 0
            for path in (directory / "model.safetensors", directory / "pytorch_model.bin")
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def validate(config, require_files=False):
    if config.get("mode", "both") != "both":
        raise ValueError("Training requires mode: both")
    if "${" in yaml.safe_dump(config):
        raise ValueError("Render the template using scripts/configure.py first")
    trainer = config["trainer"]
    if trainer["total_steps"] != 250:
        raise ValueError("The released Table 1/2 protocol uses 250 optimizer updates")
    if config["buffer"]["train_batch_size"] != 64 or config["buffer"]["batch_size"] != 16:
        raise ValueError("The released protocol uses 64 responses/update and 16 tasks/rollout batch")
    if not require_files:
        return
    models = [config["model"]["model_path"]] + [m["model_path"] for m in config["explorer"]["auxiliary_models"]]
    for model in models:
        p = Path(model)
        if not (p / "config.json").is_file() or not any(p.glob("*.safetensors")):
            raise ValueError(f"Missing Hugging Face model weights: {p}")
    taskset = config["buffer"]["explorer_input"]["taskset"]
    required = [taskset["path"]]
    for key in ("action_completion_reference_path", "action_completion_index_path"):
        if key in taskset["workflow_args"]:
            required.append(taskset["workflow_args"][key])
    for path in required:
        if not Path(path).is_file():
            raise ValueError(f"Missing data: {path}. Run scripts/prepare_data.py first.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    config = yaml.safe_load(args.config.read_text())
    try:
        validate(config, require_files=not args.dry_run)
    except (ValueError, KeyError) as exc:
        p.error(str(exc))
    command = ["trinity", "run", "--config", str(args.config.resolve())]
    if args.dry_run:
        print(json.dumps({"command": command, "workflow": config["buffer"]["explorer_input"]["default_workflow_type"],
                          "updates": config["trainer"]["total_steps"], "launched": False}, indent=2))
        return 0
    run_dir = Path(config["checkpoint_root_dir"]).parent
    if (run_dir / "training.log").exists():
        p.error("Training log already exists. Render a fresh --run-name to avoid mixing runs.")
    for directory in (run_dir, run_dir / "buffer", Path(config["monitor"]["cache_dir"])):
        directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({k: str(v) for k, v in config["explorer"].get("env_vars", {}).items()})
    for key in ("TMPDIR", "RAY_TMPDIR", "HF_HOME"):
        if env.get(key):
            Path(env[key]).mkdir(parents=True, exist_ok=True)
    started = time.time()
    start = time.monotonic()
    with (run_dir / "training.log").open("w") as log:
        process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - start
    # A checkpoint directory alone does not certify a successful final update.
    checkpoints = list((run_dir / "checkpoints").glob("**/global_step_250/actor/huggingface/config.json"))
    completed_checkpoints = []
    for checkpoint in checkpoints:
        marker = checkpoint.parents[3] / "training_complete.json"
        try:
            completion = json.loads(marker.read_text())
            if (
                completion.get("complete") is True
                and completion.get("completed_updates") == config["trainer"]["total_steps"]
                and completion.get("expected_updates") == config["trainer"]["total_steps"]
                and completion.get("finished_unix", 0) >= started
                and checkpoint_export_complete(checkpoint.parent)
            ):
                completed_checkpoints.append(checkpoint)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    complete = process.returncode == 0 and bool(completed_checkpoints)
    report = dict(complete=complete, process_exit_code=process.returncode,
        training_wall_clock_seconds=elapsed, process_started_unix=started,
        window="training process launch to exit", final_checkpoints=[str(p.parent) for p in completed_checkpoints])
    (run_dir / "training_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if complete else (process.returncode or 1)


if __name__ == "__main__":
    raise SystemExit(main())
