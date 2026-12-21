# moe-compress

Domain-aware expert pruning for Qwen MoE (`mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit`, MLX, Apple Silicon).
Removes routed experts by calibration usage on GSM8K and measures how close the pruned model stays to
the unpruned 4-bit reference. Pruning in the sweep is mask-based (router logit `-inf`); no checkpoints are written.

## Models

Pruned with REAP, experts scored on MMLU `validation`. Accuracy is on all 14,042 MMLU test questions.

| Model | Weights | MMLU |
|---|---|---|
| [Unpruned 4-bit](https://huggingface.co/mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit) | 8.50 GB | 55.0% |
| [10% of experts removed](https://huggingface.co/sciencemj/Qwen1.5-MoE-A2.7B-Chat-4bit-REAP10-MMLU) | 7.80 GB | 53.3% |
| [20% of experts removed](https://huggingface.co/sciencemj/Qwen1.5-MoE-A2.7B-Chat-4bit-REAP20-MMLU) | 7.10 GB | 50.9% |

## Usage

```sh
uv sync
uv run pytest -q                                  # tiny random qwen2_moe, no download

# per-expert routing stats on 512 GSM8K train samples -> outputs/stats.npz
uv run moe-compress stats [--n 512] [--batch-size 4] [--out outputs/stats.npz]
# the same on the MMLU validation split, without questions that are also in test -> outputs/stats_mmlu.npz
uv run moe-compress stats --data mmlu

# one pruning point: greedy GSM8K answers + KL; rerun the same command to resume an interrupted --out
uv run moe-compress eval --method reap --ratio 0.10 --n 1319 --out outputs/x.jsonl

# write a physically smaller checkpoint (loads with stock mlx-lm)
uv run moe-compress save --method reap --ratio 0.10 --out models/qwen1.5-moe-reap10-4bit

# zero-shot MMLU from the A/B/C/D logits: unpruned reference first, then a pruned model, then compare
uv run moe-compress mmlu --out outputs/mmlu_base.jsonl
uv run moe-compress mmlu --model models/qwen1.5-moe-reap10-4bit --ref outputs/mmlu_base.jsonl --out outputs/mmlu_reap10.jsonl
uv run moe-compress mmlu-report outputs/mmlu_base.jsonl outputs/mmlu_reap10.jsonl

# sweep (next phase): prune ratio x {uniform, global}, frequency score -> CSV of size vs KL / top-1 / accuracy
# uv run moe-compress sweep ...
```

Modules: `data` (GSM8K / fineweb-edu, chat template, batching), `stats` (probed MoE block, routing stats),
`prune` (scores, keep-mask, apply mask, slice and save), `metrics` (KL, top-1, GSM8K answer parsing), `cli`.
