#!/usr/bin/env python3
"""Aggregate complete evaluation results from one checkpoint across seeds."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics

IDENTITY = ("benchmark", "model_size", "method", "checkpoint_id", "checkpoint_step")


def aggregate_seed_results(rows, expected_seeds=(42, 43, 44)):
    if not rows:
        raise ValueError("No seed results supplied")
    if any(not row.get("complete") for row in rows):
        raise ValueError("Refusing incomplete evaluations")
    seeds = [row["seed"] for row in rows]
    if len(set(seeds)) != len(seeds) or sorted(seeds) != sorted(expected_seeds):
        raise ValueError(f"Expected exactly one result for each seed {list(expected_seeds)}; got {seeds}")
    if len(rows) < 2:
        raise ValueError("Sample standard deviation requires at least two seeds")
    if any(tuple(row.get(key) for key in IDENTITY) != tuple(rows[0].get(key) for key in IDENTITY) for row in rows):
        raise ValueError("Cannot aggregate different benchmarks, methods, models, or checkpoints")
    if any(row.get("task_counts") != rows[0].get("task_counts") for row in rows):
        raise ValueError("Task coverage differs between seeds")
    if any(row.get("selection", "single_evaluation") != "single_evaluation" for row in rows):
        raise ValueError("Expected one unselected evaluation result per seed")
    keys = set(rows[0]["metrics"])
    if any(set(row["metrics"]) != keys for row in rows):
        raise ValueError("Metric names differ between seeds")
    output = {key: rows[0].get(key) for key in IDENTITY}
    output.update(seeds=sorted(seeds), standard_deviation="sample (ddof=1)",
                  selection="single_evaluation", task_counts=rows[0].get("task_counts"),
                  metrics={}, workbook_metrics={})
    for key in sorted(keys):
        values = [float(row["metrics"][key]) for row in rows]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite metric {key}")
        # Also report aggregation of per-seed metrics rounded to two decimals.
        rounded = [float(row.get("workbook_metrics", {}).get(key, round(row["metrics"][key], 2))) for row in rows]
        for name, array in (("metrics", values), ("workbook_metrics", rounded)):
            output[name][key] = {"mean": statistics.mean(array), "std": statistics.stdev(array)}
    times = [row.get("training_wall_clock_seconds") for row in rows]
    if any(value != times[0] for value in times):
        raise ValueError("Training wall-clock time must describe the same single training run")
    output["training_wall_clock_seconds"] = times[0]
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True,
                        help="Seed JSONs emitted by evaluate.py")
    parser.add_argument("--output", type=Path, help="Write the JSON result")
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args(argv)
    try:
        result = aggregate_seed_results([json.loads(path.read_text()) for path in args.inputs], args.expected_seeds)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
