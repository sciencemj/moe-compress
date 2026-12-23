# moe-compress

Domain-aware expert pruning for Qwen MoE (`mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit`, MLX, Apple Silicon).
Also supports Granite MoE (`granitemoe`), with quantized variants measured against the 16-bit original.
Removes routed experts by calibration usage on GSM8K and measures how close the pruned model stays to
the unpruned 4-bit reference. Pruning in the sweep is mask-based (router logit `-inf`); no checkpoints are written.

## Models

### Qwen1.5-MoE

Pruned with REAP, experts scored on MMLU `validation`. Accuracy is on all 14,042 MMLU test questions.

| Model | Weights | MMLU |
|---|---|---|
| [Unpruned 4-bit](https://huggingface.co/mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit) | 8.50 GB | 55.0% |
| [10% of experts removed](https://huggingface.co/sciencemj/Qwen1.5-MoE-A2.7B-Chat-4bit-REAP10-MMLU) | 7.80 GB | 53.3% |
| [20% of experts removed](https://huggingface.co/sciencemj/Qwen1.5-MoE-A2.7B-Chat-4bit-REAP20-MMLU) | 7.10 GB | 50.9% |

### Granite 3.1

Made from `ibm-granite/granite-3.1-3b-a800m-instruct`. The goal was to lose at most 10% of the 16-bit score on each
test; only the 2.00 GB model meets it.

| Model | Weights | GSM8K | MMLU |
|---|---|---|---|
| [16-bit original](https://huggingface.co/ibm-granite/granite-3.1-3b-a800m-instruct) | 6.60 GB | 61.0% | 50.1% |
| Plain 4-bit (not published) | 1.86 GB | 47.8% | 45.7% |
| [Experts 4-bit, rest 8-bit](https://huggingface.co/sciencemj/granite-3.1-3b-a800m-instruct-MLX-experts4bit-rest8bit) | 2.00 GB | 59.1% | 50.0% |
| [Experts 3-bit, rest 8-bit, DWQ](https://huggingface.co/sciencemj/granite-3.1-3b-a800m-instruct-MLX-experts3bit-rest8bit-DWQ) | 1.62 GB | 51.2% | 47.4% |
| [Experts 4-bit, rest 8-bit, 9 of 40 experts removed, DWQ](https://huggingface.co/sciencemj/granite-3.1-3b-a800m-instruct-MLX-experts4bit-rest8bit-REAP9of40-DWQ) | 1.61 GB | 51.6% | 44.0% |

Accuracy is on all 1,319 GSM8K and 14,042 MMLU test questions. Routers stay at 16 bits in every quantized model.
DWQ (distilled weight quantization) tunes the quantization scales and biases to match the 16-bit model's outputs;
here it tuned only those of the experts.

## Usage

```sh
uv sync
uv run pytest -q                                  # tiny random models, no download

# per-expert routing stats on 512 GSM8K train samples -> outputs/stats.npz
uv run moe-compress stats [--n 512] [--batch-size 4] [--out outputs/stats.npz]
# the same on the MMLU validation split, without questions that are also in test -> outputs/stats_mmlu.npz
uv run moe-compress stats --data mmlu

# greedy GSM8K answers: the reference first, then a pruning point with answer agreement and, with --self-kl, KL against
# the same model without the mask. Rerun the same command to resume an interrupted --out
uv run moe-compress eval --method none --n 1319 --out outputs/base.jsonl
uv run moe-compress eval --method reap --ratio 0.10 --n 1319 --self-kl --baseline outputs/base.jsonl --out outputs/x.jsonl

# write a physically smaller checkpoint (loads with stock mlx-lm)
uv run moe-compress save --method reap --ratio 0.10 --out models/qwen1.5-moe-reap10-4bit

# zero-shot MMLU from the A/B/C/D logits: unpruned reference first, then a pruned model, then compare
uv run moe-compress mmlu --out outputs/mmlu_base.jsonl
uv run moe-compress mmlu --model models/qwen1.5-moe-reap10-4bit --ref outputs/mmlu_base.jsonl --out outputs/mmlu_reap10.jsonl
uv run moe-compress mmlu-report outputs/mmlu_base.jsonl outputs/mmlu_reap10.jsonl

# quantized variants from 16-bit weights: 4-bit, routed experts 3-bit, routers left at 16-bit
uv run moe-compress quantize --model ibm-granite/granite-3.1-3b-a800m-instruct --expert-bits 3 --out models/granite-e3

# per-question GSM8K KL against another model: the reference stores its hidden states, later runs read them
uv run moe-compress kl --model ibm-granite/granite-3.1-3b-a800m-instruct --out outputs/granite_kl_g0.jsonl
uv run moe-compress kl --model models/granite-e3 --ref outputs/granite_kl_g0.jsonl --out outputs/granite_kl_e3.jsonl

# sweep (next phase): prune ratio x {uniform, global}, frequency score -> CSV of size vs KL / top-1 / accuracy
# uv run moe-compress sweep ...
```

Modules: `data` (GSM8K / fineweb-edu, chat template, batching), `stats` (probed MoE block, routing stats),
`prune` (scores, keep-mask, apply mask, slice, quantize and save), `metrics` (KL, top-1, GSM8K answer parsing), `cli`.
