# ActFirst-OPD

Run commands from the repository root. Training and evaluation require
8 NVIDIA A100 80GB GPUs, a CUDA toolkit, and Conda.

## 1. Install

```bash
conda create -n actfirst-opd -c conda-forge python=3.10.20 openjdk=17 pip -y
conda activate actfirst-opd
python -m pip install -r requirements.txt
python -m pip install --no-deps -e ./TCOD
python -m pip install flash-attn==2.8.1 --no-build-isolation
```

## 2. Prepare data

```bash
python scripts/prepare_data.py
```

Install the environment assets for the benchmark you will use.

**ALFWorld**

```bash
export ALFWORLD_DATA="$PWD/external/alfworld"
alfworld-download
```

**WebShop**

```bash
export WEBSHOP_PATH="$PWD/external/webshop"
export WEBSHOP_GOAL_SEED=233
bash scripts/setup_webshop.sh
```

**ScienceWorld:** installed through `requirements.txt`; requires Java 17.

## 3. Download models

| Model | ModelScope | Hugging Face |
| --- | --- | --- |
| Qwen3-0.6B | [Download](https://modelscope.cn/models/Qwen/Qwen3-0.6B) | [Download](https://huggingface.co/Qwen/Qwen3-0.6B) |
| Qwen3-1.7B | [Download](https://modelscope.cn/models/Qwen/Qwen3-1.7B) | [Download](https://huggingface.co/Qwen/Qwen3-1.7B) |
| Qwen3-4B | [Download](https://modelscope.cn/models/Qwen/Qwen3-4B) | [Download](https://huggingface.co/Qwen/Qwen3-4B) |
| Qwen3-8B (teacher initialization only) | [Download](https://modelscope.cn/models/Qwen/Qwen3-8B) | [Download](https://huggingface.co/Qwen/Qwen3-8B) |

Download the student into `models/Qwen3-{size}`. Example:

```bash
python -c 'from modelscope import snapshot_download; snapshot_download("Qwen/Qwen3-1.7B", local_dir="models/Qwen3-1.7B")'
```

Training also requires a task-specialized Qwen3-8B teacher at
`models/teachers/{alfworld,webshop,scienceworld}/`.
**These teacher checkpoints will be released upon paper acceptance.** Base Qwen3-8B
cannot replace them. Evaluation of an existing student checkpoint needs no teacher.

Use `--student-model` and `--teacher-model` to supply other local paths.

## 4. Train

Example: ActFirst-OPD, Qwen3-1.7B, ALFWorld.

```bash
python scripts/configure.py --benchmark alfworld --method actfirst \
  --student-size 1.7B --run-name alfworld-actfirst-1.7B-run1 \
  --output outputs/configs/alfworld-actfirst-1.7B.yaml

# Skip if a Ray cluster is already running on the allocated GPUs.
ray start --head --num-gpus=8 --include-dashboard=false --temp-dir=/tmp/actfirst-ray

python scripts/train.py --config outputs/configs/alfworld-actfirst-1.7B.yaml
```

| Flag | Choices |
| --- | --- |
| `--benchmark` | `alfworld`, `webshop`, `scienceworld` |
| `--method` | `actfirst`, `vanilla`, `tcod-f2b`, `turnopd`, `wo-id` |
| `--student-size` | `0.6B`, `1.7B`, `4B` |

Use a new `--run-name` for each run. Configurations are in `configs/`.
Training uses 250 optimizer updates; `buffer.total_steps: 500` limits collection.
Logs, checkpoints, and `training_summary.json` are saved under `outputs/{run-name}/`.

## 5. Evaluate

Continue the example on the eight-GPU Ray cluster:

```bash
ACTFIRST_RUN=outputs/alfworld-actfirst-1.7B-run1
ACTFIRST_CHECKPOINT="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["final_checkpoints"][0])' "$ACTFIRST_RUN/training_summary.json")"
ACTFIRST_SECONDS="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["training_wall_clock_seconds"])' "$ACTFIRST_RUN/training_summary.json")"
ACTFIRST_EVAL="$ACTFIRST_RUN/evaluation"

python scripts/configure.py --mode eval --benchmark alfworld --student-size 1.7B \
  --student-model "$ACTFIRST_CHECKPOINT" --output "$ACTFIRST_RUN/eval.yaml"

python scripts/evaluate.py --benchmark alfworld --config "$ACTFIRST_RUN/eval.yaml" \
  --checkpoint "$ACTFIRST_CHECKPOINT" --checkpoint-step 250 \
  --method actfirst --model-size 1.7B --seeds 42 43 44 \
  --training-wall-clock-seconds "$ACTFIRST_SECONDS" --output-dir "$ACTFIRST_EVAL"
```

Use a new evaluation output directory. For an existing checkpoint, set
`ACTFIRST_CHECKPOINT` to its path; omit `--training-wall-clock-seconds` if unknown.
For zero-shot evaluation, use the base student and `--method zero-shot`, and omit
`--checkpoint-step`. For teacher evaluation, use its specialized checkpoint,
configure with `--student-size 8B`, and evaluate with `--method teacher --model-size 8B`.

## 6. Aggregate results

```bash
python scripts/summarize_results.py \
  --inputs "$ACTFIRST_EVAL/seed-42.json" "$ACTFIRST_EVAL/seed-43.json" "$ACTFIRST_EVAL/seed-44.json" \
  --output "$ACTFIRST_EVAL/aggregate.json"
```

The output reports mean and sample standard deviation across evaluation seeds.
Training speedup is Vanilla OPD's training time divided by the method's time
for the same benchmark and student size.
