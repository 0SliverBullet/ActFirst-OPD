#!/usr/bin/env python3
"""Prepare benchmark data and reference indexes.

Byte-offset indexes must be generated locally because the workflow loaders
validate file mtimes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


ROOT = Path(__file__).resolve().parents[1]
BUNDLED = ROOT / "data"
BENCHMARKS = ("alfworld", "webshop", "scienceworld")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except (ValueError, UnicodeDecodeError) as error:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from error


def task_key(benchmark: str, row: dict) -> str:
    if benchmark == "alfworld":
        return "/".join(Path(row["game_file"]).parts[-3:])
    if benchmark == "webshop":
        return str(row["task_id"])
    return str(row["task_desc"])


def check_asset(path: Path, asset: dict, *, unpacked: bool = False) -> dict:
    size_key = "uncompressed_size_bytes" if unpacked else "size_bytes"
    hash_key = "uncompressed_sha256" if unpacked else "sha256"
    if path.stat().st_size != asset[size_key] or sha256(path) != asset[hash_key]:
        raise ValueError(f"Checksum mismatch: {path}; restore the published asset")
    count = 0
    turns = 0
    seen = set()
    for row in rows(path):
        count += 1
        key = task_key(asset["benchmark"], row)
        if key in seen:
            raise ValueError(f"Duplicate task in {path}: {key}")
        seen.add(key)
        trajectory = row.get("trajectory", [])
        turns += len(trajectory)
        if asset["role"].startswith("reference"):
            if not trajectory:
                raise ValueError(f"Empty reference in {path}: {key}")
            for turn in trajectory:
                if not all(k in turn for k in ("observation", "observation_after", "action")):
                    raise ValueError(f"Incomplete transition in {path}: {key}")
    if count != asset["rows"] or turns != asset["turns"]:
        raise ValueError(f"Row/turn count mismatch: {path}")
    return {"path": str(path), "rows": count, "turns": turns}


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def build_index(path: Path, benchmark: str) -> dict:
    offsets = {}
    row_count = 0
    turn_count = 0
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            key = task_key(benchmark, row)
            if key in offsets:
                raise ValueError(f"Duplicate reference task in {path}: {key}")
            offsets[key] = offset
            if benchmark == "alfworld":
                offsets[row["game_file"]] = offset
            row_count += 1
            turn_count += len(row["trajectory"])
    stat = path.stat()
    payload = {
        "source_path": str(path.resolve()),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "rows": row_count,
        "task_count": row_count,
        "turn_count": turn_count,
        "game_offsets" if benchmark == "alfworld" else "task_offsets": offsets,
    }
    if benchmark == "webshop":
        payload.update(
            format_version=2,
            max_prompt_tokens=10240,
            prompt_scan_mode="history_drop_then_structural_state_compaction",
        )
    elif benchmark == "scienceworld":
        payload.update(
            format_version=1,
            max_prompt_tokens=10240,
            prompt_overflow_policy="drop_oldest_history_only",
        )
    index_path = Path(f"{path}.action_completion_index.json")
    atomic_json(index_path, payload)
    return payload


def materialize(source: Path, destination: Path, asset: dict) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        # Do not silently overwrite edited or damaged data.
        check_asset(destination, asset, unpacked=True)
        return
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        opener = gzip.open if source.suffix == ".gz" else open
        with os.fdopen(fd, "wb") as output, opener(source, "rb") as input_stream:
            shutil.copyfileobj(input_stream, output)
        if sha256(Path(temporary)) != asset["uncompressed_sha256"]:
            raise ValueError(f"Decompressed checksum mismatch: {source}")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def coverage(assets: list[dict]) -> dict:
    result = {}
    for benchmark in BENCHMARKS:
        selected = [asset for asset in assets if asset["benchmark"] == benchmark]
        if not selected:
            continue
        train_asset = next(asset for asset in selected if asset["role"] == "train")
        train_keys = {task_key(benchmark, row) for row in rows(BUNDLED / train_asset["path"])}
        for asset in selected:
            if not asset["role"].startswith("reference"):
                continue
            reference_keys = {task_key(benchmark, row) for row in rows(BUNDLED / asset["path"])}
            extra = reference_keys - train_keys
            if extra:
                raise ValueError(f"Reference contains non-training tasks: {asset['path']}")
            missing = sorted(train_keys - reference_keys)
            result[asset["path"]] = {
                "train_tasks": len(train_keys),
                "reference_tasks": len(reference_keys),
                "missing_tasks": len(missing),
            }
            expected_missing = 161 if benchmark == "alfworld" and asset["role"] == "reference" else 0
            if len(missing) != expected_missing:
                raise ValueError(f"Unexpected reference coverage: {asset['path']}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("all", *BENCHMARKS), default="all")
    parser.add_argument("--check", action="store_true", help="Verify bundled archives and task coverage; write nothing")
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(os.environ.get("ACTFIRST_DATA_ROOT", str(BUNDLED))),
        help="Prepared-data directory; defaults to ACTFIRST_DATA_ROOT or repository data/",
    )
    args = parser.parse_args()
    manifest = json.loads((BUNDLED / "manifest.json").read_text(encoding="utf-8"))
    assets = [asset for asset in manifest["assets"] if args.benchmark in ("all", asset["benchmark"])]
    checked = []
    for asset in assets:
        source = BUNDLED / asset["path"]
        checked.append(check_asset(source, asset))
        if not args.check:
            relative = Path(asset["path"])
            if relative.suffix == ".gz":
                relative = relative.with_suffix("")
            destination = args.output_dir.resolve() / relative
            materialize(source, destination, asset)
            if asset["role"].startswith("reference"):
                build_index(destination, asset["benchmark"])
    print(json.dumps({
        "mode": "check" if args.check else "prepare",
        "asset_count": len(checked),
        "rows": sum(item["rows"] for item in checked),
        "reference_coverage": coverage(assets),
        "output_dir": None if args.check else str(args.output_dir.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
