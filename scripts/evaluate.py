#!/usr/bin/env python3
"""Evaluate a fixed checkpoint across seeds and save task-performance metrics."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {"alfworld": {"seen": 140, "unseen": 134}, "webshop": {"test": 100},
          "scienceworld": {"test": 150}}
TASK_TYPES = {"pick_and_place_simple": "Pick", "look_at_obj_in_light": "Look",
              "pick_clean_then_place_in_recep": "Clean", "pick_heat_then_place_in_recep": "Heat",
              "pick_cool_then_place_in_recep": "Cool", "pick_two_obj_and_place": "Pick2"}


def metric_value(metrics, name):
    """Read the one-attempt metric, never substitute a best-of-k statistic."""
    aliases = [name, name.removeprefix("eval/"), name.replace("eval/", "bench/", 1)]
    for alias in aliases:
        for suffix in ("", "/mean", "/mean@1"):
            if alias + suffix in metrics:
                value = float(metrics[alias + suffix])
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite metric: {name}")
                return value
    raise ValueError(f"Missing metric: {name}")


def extract_metrics(metrics, benchmark, counts=None):
    """Consume workflow metrics with explicit units and complete task coverage."""
    counts = COUNTS[benchmark] if counts is None else counts
    result = {}
    for split, expected in counts.items():
        taskset = f"alfworld_eval_{split}" if benchmark == "alfworld" else f"{benchmark}_eval"
        prefix = f"eval/{taskset}/"
        finished = metric_value(metrics, prefix + "finished_task_count")
        if finished != expected:
            raise ValueError(f"Incomplete {taskset}: {finished:g}/{expected} tasks")
        executed = metric_value(metrics, prefix + "execution_success_task_count")
        failed = metric_value(metrics, prefix + "failed_task_count")
        if executed != expected or failed != 0:
            raise ValueError(
                f"Failed {taskset} execution: {executed:g}/{expected} tasks, {failed:g} failures"
            )
        success_name = "env_success" if benchmark == "scienceworld" else "env_done"
        required = [success_name, "env_rounds"]
        if benchmark != "alfworld":
            required.append("score")
        for name in required:
            valid = metric_value(metrics, prefix + name + "/valid_task_count")
            if valid != expected:
                raise ValueError(
                    f"Incomplete {taskset}/{name}: {valid:g}/{expected} valid task values"
                )
        success = metric_value(metrics, prefix + success_name)
        rounds = metric_value(metrics, prefix + "env_rounds")
        if not 0 <= success <= 1 or not 0 <= rounds <= (15 if benchmark == "webshop" else 30):
            raise ValueError(f"Invalid success/round metric in {taskset}")
        if benchmark == "alfworld":
            result[f"{split}_sr"] = success * 100
            result[f"{split}_round"] = rounds
        else:
            # Both packaged workflows already emit score on [0,100]. In
            # particular a valid score of 0.5 must stay 0.5, not become 50.
            score = metric_value(metrics, prefix + "score")
            if not 0 <= score <= 100:
                raise ValueError(f"Score outside [0,100]: {score}")
            result.update(score=score, sr=success * 100, round=rounds)
    if benchmark == "alfworld":
        total = sum(counts.values())
        result["sr"] = sum(result[f"{s}_sr"] * n for s, n in counts.items()) / total
        result["round"] = sum(result[f"{s}_round"] * n for s, n in counts.items()) / total
    return result


def alfworld_episode_metrics(progress_text, tasksets):
    """Use complete episode records for exact task-weighted ALFWorld metrics.

    tasksets maps seen/unseen to JSONL task dictionaries. Duplicate episode
    records are rejected: silently choosing a repeated attempt changes the
    scientific result.
    """
    completed = {split: {} for split in tasksets}
    pattern = re.compile(r"EPISODE_ROLLOUT_DONE .*?task_index=(\d+).*?game_file=(\S+).*?env_done=(True|False).*?env_rounds=(\d+)")
    for match in pattern.finditer(progress_text):
        index, game, success, rounds = match.groups()
        split = "unseen" if "valid_unseen" in game else "seen" if "valid_seen" in game else None
        if split not in completed:
            continue
        index = int(index)
        if index in completed[split]:
            raise ValueError(f"Duplicate ALFWorld episode: {split}/{index}")
        if index >= len(tasksets[split]):
            raise ValueError(f"Unexpected ALFWorld task: {split}/{index}")
        completed[split][index] = (int(success == "True"), int(rounds))
    result, types = {}, {label: [] for label in TASK_TYPES.values()}
    total_success = total_rounds = total_count = 0
    for split, tasks in tasksets.items():
        if not tasks or set(completed[split]) != set(range(len(tasks))):
            raise ValueError(f"Incomplete ALFWorld episode records for {split}")
        successes = rounds = 0
        for index, task in enumerate(tasks):
            success, turns = completed[split][index]
            if not 0 <= turns <= 30:
                raise ValueError(f"Invalid ALFWorld rounds: {turns}")
            kind = next((label for prefix, label in TASK_TYPES.items()
                         if any(part.startswith(prefix) for part in Path(task["game_file"]).parts)), None)
            if kind is None:
                raise ValueError("Unknown ALFWorld task category")
            types[kind].append(success)
            successes += success
            rounds += turns
        result[f"{split}_sr"] = 100 * successes / len(tasks)
        result[f"{split}_round"] = rounds / len(tasks)
        total_success += successes
        total_rounds += rounds
        total_count += len(tasks)
    result.update(sr=100 * total_success / total_count, round=total_rounds / total_count)
    result.update({f"type_{kind.lower()}_sr": 100 * sum(values) / len(values)
                   for kind, values in types.items() if values})
    return result


def render_config(base, benchmark, checkpoint, seed, output_dir):
    config = copy.deepcopy(base)
    if config.get("mode") != "bench":
        raise ValueError("Supply an evaluation configuration (mode: bench), not a training configuration")
    config.update(project="ActFirst-OPD-evaluation", group=benchmark, name=f"seed-{seed}",
                  checkpoint_root_dir=str(output_dir / "runtime"), continue_from_checkpoint=False)
    # Match the original evaluation-only configs; no training algorithm,
    # experience queue, optimizer, or weight synchronization is needed here.
    config["algorithm"] = {"algorithm_type": "grpo", "repeat_times": 1}
    config["trainer"] = {"trainer_type": "tinker"}
    config["synchronizer"] = {"sync_method": "checkpoint", "sync_style": "fixed",
                              "sync_interval": 1, "sync_timeout": 3600}
    model = config.setdefault("model", {})
    model.update(model_path=str(checkpoint), max_model_len=22528, max_prompt_tokens=20480,
                 max_response_tokens=2048, enable_prompt_truncation=True)
    config.setdefault("cluster", {}).update(node_num=1, gpu_per_node=8)
    buffer = config.setdefault("buffer", {})
    buffer["batch_size"] = 64
    buffer.pop("trainer_input", None)
    buffer.pop("total_steps", None)
    buffer.pop("train_batch_size", None)
    explorer_input = buffer.setdefault("explorer_input", {})
    explorer_input.pop("taskset", None)
    explorer_input.pop("tasksets", None)
    explorer_input["default_workflow_type"] = f"OPD_{benchmark}_workflow"
    explorer_input["default_eval_workflow_type"] = f"OPD_{benchmark}_workflow"
    tasksets = explorer_input.get("eval_tasksets", [])
    expected_splits = list(COUNTS[benchmark])
    if len(tasksets) != len(expected_splits):
        raise ValueError(f"Expected {len(expected_splits)} {benchmark} evaluation tasksets")
    for taskset, split in zip(tasksets, expected_splits):
        taskset.update(name=f"alfworld_eval_{split}" if benchmark == "alfworld" else f"{benchmark}_eval",
                       repeat_times=1, total_steps=COUNTS[benchmark][split],
                       default_workflow_type=f"OPD_{benchmark}_workflow")
        taskset["task_selector"] = {"selector_type": "sequential", "seed": seed}
        taskset["rollout_args"] = dict(temperature=0.4, top_p=1.0, top_k=-1, seed=seed,
                                      logprobs=0, max_prompt_tokens=20480, max_response_tokens=2048,
                                      thinking_budget_tokens=1920, thinking_budget_action_reserve_tokens=128)
        taskset.setdefault("workflow_args", {}).update(
            temperature=0.4, max_env_steps=15 if benchmark == "webshop" else 30)
    explorer = config.setdefault("explorer", {})
    explorer.update(eval_on_startup=True, runner_per_model=8 if benchmark == "alfworld" else 4,
                    concurrent_mode="asynchronous" if benchmark == "alfworld" else "sequential",
                    max_timeout=14400, max_retry_times=0, bench_on_latest_checkpoint=False,
                    auxiliary_models=[])
    explorer.setdefault("rollout_model", {}).update(model_path=str(checkpoint),
        max_model_len=22528, max_prompt_tokens=20480, max_response_tokens=2048,
        engine_num=8, tensor_parallel_size=1,
        enable_thinking=True, enable_prefix_caching=False, enable_chunked_prefill=True,
        gpu_memory_utilization=0.82, dtype="bfloat16", seed=seed)
    progress = output_dir / f"seed-{seed}.progress.log"
    env_vars = explorer.setdefault("env_vars", {})
    env_vars["CAUSAL_OPD_PROGRESS_LOG"] = str(progress)
    env_vars["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "TCOD"), env_vars.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))]))
    config.setdefault("monitor", {}).update(monitor_type="tensorboard", cache_dir=str(output_dir / f"seed-{seed}-monitor"))
    return config


def read_scalars(config):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    candidates = [Path(config["checkpoint_root_dir"]) / config["project"] / config["group"] /
                  config["name"] / "monitor" / "tensorboard" / "benchmark",
                  Path(config["monitor"]["cache_dir"]) / "tensorboard" / "benchmark"]
    for directory in candidates:
        if directory.exists():
            accumulator = EventAccumulator(str(directory), size_guidance={"scalars": 0})
            accumulator.Reload()
            result = {tag: accumulator.Scalars(tag)[-1].value
                      for tag in accumulator.Tags().get("scalars", []) if accumulator.Scalars(tag)}
            if result:
                return result
    raise ValueError("Evaluation produced no TensorBoard benchmark scalars")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=COUNTS, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local Hugging Face model directory")
    parser.add_argument("--checkpoint-id", help="Portable model label recorded in seed results")
    parser.add_argument("--checkpoint-step", type=int, help="Explicit training update; no checkpoint selection is performed")
    parser.add_argument("--method", required=True)
    parser.add_argument("--model-size", choices=["0.6B", "1.7B", "4B", "8B"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--training-wall-clock-seconds", type=float)
    parser.add_argument("--dry-run", action="store_true", help="Write evaluation configurations without running evaluation")
    args = parser.parse_args(argv)
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Seeds must be unique")
    import yaml
    base = yaml.safe_load(args.config.read_text())
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Use a new or empty output directory; existing evaluation artifacts are never overwritten")
    if not args.dry_run and not (args.checkpoint / "config.json").is_file():
        parser.error("Checkpoint is missing config.json; provide local model weights")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve()
    configs = []
    for seed in args.seeds:
        config = render_config(base, args.benchmark, checkpoint, seed, output)
        path = output / f"seed-{seed}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        configs.append((seed, config, path))
    if args.dry_run:
        print(f"Rendered {len(configs)} evaluation configurations in {output}; no evaluation launched.")
        return 0
    for seed, config, path in configs:
        env = os.environ.copy()
        env.update({k: str(v) for k, v in config["explorer"]["env_vars"].items()})
        for key in ("TMPDIR", "RAY_TMPDIR", "HF_HOME", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE"):
            if env.get(key):
                Path(env[key]).mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        with (output / f"seed-{seed}.log").open("w") as log:
            subprocess.run(["trinity", "run", "--config", str(path)], cwd=ROOT, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        scalars = read_scalars(config)
        metrics = extract_metrics(scalars, args.benchmark)
        if args.benchmark == "alfworld":
            tasksets = {}
            for split, taskset in zip(COUNTS["alfworld"], config["buffer"]["explorer_input"]["eval_tasksets"]):
                data_path = Path(taskset["path"])
                if data_path.is_dir():
                    data_path /= "test.jsonl" if split == "seen" else "test_unseen.jsonl"
                tasksets[split] = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
            metrics = alfworld_episode_metrics((output / f"seed-{seed}.progress.log").read_text(), tasksets)
        summary = dict(schema_version=1, benchmark=args.benchmark, method=args.method,
                       model_size=args.model_size, checkpoint_id=args.checkpoint_id or hashlib.sha256(str(checkpoint).encode()).hexdigest(),
                       checkpoint_step=args.checkpoint_step, seed=seed, task_counts=COUNTS[args.benchmark],
                       metrics=metrics, workbook_metrics={key: round(value, 2) for key, value in metrics.items()},
                       evaluation_seconds=time.monotonic() - start,
                       training_wall_clock_seconds=args.training_wall_clock_seconds,
                       selection="single_evaluation", complete=True)
        (output / f"seed-{seed}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Completed seed {seed}: {json.dumps(summary['workbook_metrics'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
