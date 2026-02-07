# NVIDIA Transformer Engine FP8 Training Quickstart

> Progressively optimize a Transformer decoder layer from pure PyTorch to fully fused Transformer Engine modules with FP8 precision, benchmarking each stage.

## Overview

### What is this?

A step-by-step guide that takes a standard PyTorch Transformer decoder layer and incrementally replaces its components with NVIDIA Transformer Engine (TE) equivalents, culminating in FP8 (8-bit floating point) mixed-precision training. Each stage is benchmarkable so you can measure the speedup at every optimization level.

### Why use this?

Training large Transformer models is compute-intensive. FP8 precision on NVIDIA Hopper, Ada, and Blackwell GPUs can deliver significant speedups with minimal accuracy loss, but adopting it requires understanding TE's module hierarchy, FP8 recipes, and kernel fusion opportunities. This workflow removes the guesswork by providing a structured migration path with working code at every stage.

### When to use this?

Use this workflow when:
- You are starting a new Transformer-based model and want FP8 training from the start
- You have an existing PyTorch Transformer and want to migrate it to TE incrementally
- You want to benchmark the performance impact of each TE optimization stage
- You need a reference implementation for TE module usage and FP8 configuration

**Example use cases:**
- Benchmarking FP8 vs BF16 throughput on your specific GPU hardware
- Migrating a GPT-style model to use TE's fused kernels
- Learning TE's API by working through progressive optimization stages

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with Compute Capability 8.0+ (Ampere, Ada, Hopper, Blackwell)
  - FP8 requires Compute Capability 8.9+ (Ada, Hopper, Blackwell)
- CUDA 12.0+
- PyTorch 2.1+
- NVIDIA Transformer Engine 1.0+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-transformerengine-fp8-training-quickstart.git
cd workflow-nvidia-transformerengine-fp8-training-quickstart
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run all 6 optimization steps and compare performance
python scripts/run_all_steps.py

# Run with a custom configuration
python scripts/run_all_steps.py --config config/default.yaml

# Run without FP8 (BF16 only) for comparison
python scripts/run_all_steps.py --no-fp8
```

---

## Project Structure

```
workflow-nvidia-transformerengine-fp8-training-quickstart/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Model, data, FP8, and benchmark settings
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline.py           # Step 1: Pure PyTorch baseline
│   │   ├── te_unfused.py         # Step 2: te.Linear + te.LayerNorm
│   │   ├── te_attention.py       # Step 3: + te.DotProductAttention
│   │   └── te_fused.py           # Step 5: te.LayerNormLinear + te.LayerNormMLP
│   ├── training/
│   │   ├── __init__.py
│   │   ├── benchmark.py          # GPU timing with CUDA events
│   │   └── recipes.py            # Step 4: FP8 recipe configuration
│   └── utils/
│       ├── __init__.py
│       ├── attention.py          # Pure PyTorch dot-product attention
│       └── config.py             # YAML config loading
└── scripts/
    ├── run_all_steps.py          # Run all 6 steps with benchmarking
    ├── run_single_step.py        # Run a single step for focused testing
    └── train.py                  # End-to-end training loop (Step 6)
```

**Why this structure?** Each optimization stage maps to a separate model file in `src/models/`, making it easy to compare implementations side by side. Training utilities (benchmarking, FP8 recipes) are separated from model definitions because they are orthogonal concerns. Entry points in `scripts/` provide different ways to exercise the workflow depending on whether you want a full comparison, a focused single-step test, or an actual training loop.

---

## Configuration

All parameters are configurable via `config/default.yaml`. You can also override FP8 behavior at the command line.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.hidden_size` | Model dimension (must be divisible by `num_attention_heads`) | `4096` |
| `model.ffn_hidden_size` | MLP intermediate dimension (typically 4x `hidden_size`) | `16384` |
| `model.num_attention_heads` | Number of attention heads | `32` |
| `data.sequence_length` | Input sequence length | `2048` |
| `data.batch_size` | Batch size | `4` |
| `data.dtype` | Base precision: `bfloat16`, `float16`, or `float32` | `bfloat16` |
| `fp8.enabled` | Enable FP8 for steps 4-6 | `true` |
| `fp8.recipe` | FP8 scaling strategy: `delayed` | `delayed` |
| `fp8.amax_history_len` | Number of past amax values for delayed scaling | `16` |
| `benchmark.timing_iters` | Number of timed iterations | `100` |

---

## Detailed Usage

### The 6 Optimization Steps

| Step | What Changes | Module Used |
|------|-------------|-------------|
| 1 | Baseline implementation | `torch.nn.Linear`, `torch.nn.LayerNorm` |
| 2 | Swap to TE modules (no FP8 yet) | `te.Linear`, `te.LayerNorm` |
| 3 | Replace attention backend | `te.DotProductAttention` |
| 4 | Enable FP8 via autocast | `te.autocast` + `DelayedScaling` recipe |
| 5 | Fuse LayerNorm + Linear/MLP | `te.LayerNormLinear`, `te.LayerNormMLP` |
| 6 | Use ready-made TE layer | `te.TransformerLayer` |

### Running Individual Steps

```bash
# Benchmark just the baseline
python scripts/run_single_step.py --step 1

# Benchmark the fully optimized TE layer with FP8
python scripts/run_single_step.py --step 6

# Benchmark fused modules without FP8
python scripts/run_single_step.py --step 5 --no-fp8
```

### Training Loop

The `train.py` script runs a simple training loop using the fully optimized `te.TransformerLayer` (Step 6) with synthetic data:

```bash
# Default: 50 steps with FP8
python scripts/train.py

# More steps, custom learning rate
python scripts/train.py --steps 200 --lr 5e-5

# Train without FP8 for comparison
python scripts/train.py --no-fp8
```

### Reducing GPU Memory Usage

If you encounter out-of-memory errors, reduce `batch_size` or `hidden_size` in the config:

```yaml
# config/small.yaml — suitable for GPUs with 16GB VRAM
model:
  hidden_size: 1024
  ffn_hidden_size: 4096
  num_attention_heads: 16
data:
  sequence_length: 512
  batch_size: 2
```

---

## References

- [NVIDIA Transformer Engine GitHub](https://github.com/NVIDIA/TransformerEngine)
- [Transformer Engine User Guide](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/index.html)
- [Getting Started with TE (PyTorch)](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/getting_started.html)
- [FP8 Formats for Deep Learning (paper)](https://arxiv.org/abs/2209.05433)

---

## License

This project is provided under the Apache License 2.0. See the NVIDIA Transformer Engine repository for the original source code license.
