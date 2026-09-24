#!/usr/bin/env python3
"""Render benchmark configurations for training or evaluation."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
from string import Template

import yaml

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ("alfworld", "webshop", "scienceworld")
METHODS = ("vanilla", "tcod-f2b", "turnopd", "wo-id", "actfirst")


def substitute(value, variables):
    if isinstance(value, str):
        return Template(value).substitute(variables)
    if isinstance(value, list):
        return [substitute(item, variables) for item in value]
    if isinstance(value, dict):
        return {key: substitute(item, variables) for key, item in value.items()}
    return value


def build_config(args):
    data = Path(args.data_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    run_name = args.run_name or f"{args.benchmark}-{args.method}-{args.student_size}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_name):
        raise ValueError("Run name must contain only letters, numbers, '.', '_' and '-'")
    run_dir = output_root / run_name
    model_root = Path(args.model_root).expanduser().resolve()
    student = str(Path(args.student_model).expanduser().resolve()) if args.student_model else str(model_root / f"Qwen3-{args.student_size}")
    teacher = str(Path(args.teacher_model).expanduser().resolve()) if args.teacher_model else str(model_root / "teachers" / args.benchmark)
    webshop = str(Path(os.environ.get("WEBSHOP_PATH", ROOT / "external/webshop")).expanduser().resolve())
    alfworld = str(Path(os.environ.get("ALFWORLD_DATA", ROOT / "external/alfworld")).expanduser().resolve())
    # Keep Ray's Unix socket path short; user may override for a cluster.
    tmp = str(Path(os.environ.get("ACTFIRST_TMPDIR", "/tmp/actfirst")))
    variables = dict(RUN_NAME=run_name, RUN_DIR=str(run_dir), DATA_ROOT=str(data),
        STUDENT_MODEL=student, TEACHER_MODEL=teacher, CACHE_DIR=str(ROOT / ".cache"),
        TMP_DIR=tmp, RAY_TMP_DIR=os.environ.get("RAY_TMPDIR", "/tmp/actfirst-ray"),
        ALFWORLD_DATA=alfworld, WEBSHOP_PATH=webshop,
        PYTHONPATH=os.pathsep.join([str(ROOT / "TCOD"), webshop]))
    template_path = ROOT / "configs" / args.benchmark / f"{args.method}.yaml"
    config = substitute(yaml.safe_load(Path(template_path).read_text()), variables)
    if args.mode == "eval":
        # Reuse the canonical evaluation renderer for a reference-free policy.
        from evaluate import render_config
        config["mode"] = "bench"
        config = render_config(config, args.benchmark, Path(student), 42, run_dir / "evaluation")
        model = config["explorer"]["rollout_model"]
        model.update(model_path=student, max_model_len=22528,
                     max_prompt_tokens=20480, max_response_tokens=2048)
    return config


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    p.add_argument("--method", choices=METHODS, default="actfirst")
    p.add_argument("--student-size", choices=["0.6B", "1.7B", "4B", "8B"], default="1.7B")
    p.add_argument("--mode", choices=["train", "eval"], default="train")
    p.add_argument("--student-model", help="Local Hugging Face model directory")
    p.add_argument("--teacher-model", help="Local task-specialized teacher directory")
    p.add_argument("--data-root", default=os.environ.get("ACTFIRST_DATA_ROOT", str(ROOT / "data")))
    p.add_argument("--model-root", default=os.environ.get("ACTFIRST_MODEL_ROOT", str(ROOT / "models")))
    p.add_argument("--output-root", default=os.environ.get("ACTFIRST_OUTPUT_ROOT", str(ROOT / "outputs")))
    p.add_argument("--run-name", help="Use a fresh name for every independent training run")
    p.add_argument("--output", type=Path, required=True)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.mode == "train" and args.student_size == "8B":
        p.error("8B is a teacher/evaluation model; the released student training sizes are 0.6B, 1.7B and 4B")
    try:
        config = build_config(args)
    except (ValueError, KeyError) as exc:
        p.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Wrote {args.output}. No training or evaluation was launched.")


if __name__ == "__main__":
    main()
