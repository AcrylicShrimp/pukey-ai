# pukey-ai

Reinforcement learning and Belief Expectimax Search AI for **PUKEY GODDESS SHOT TRICK** 99-Round Challenge Mode, written in Rust with `tch-rs` (LibTorch).

Built on a pure-Rust simulator, decoupled 7-Token Entity-Attention + Shared/Soft MoE Actor/Critic networks, an Inner/Outer 4-head physical Critic trained with pure `1.0 / 0.0` round-clear rewards, custom CUDA kernels & CUDA Graphs, and AlphaZero-style Policy+Value Iteration (PVI).

---

## Results

Trained from scratch on a single RTX 4090 (~2.5 hours total) using PPO followed by Policy+Value Iteration:

| Seed | Agent | Episodes | Clear Rate | Zero-Death | Mean Round | Mean LP | Turns / Round |
|---|---|---:|---:|---:|---:|---:|---:|
| `9200000` | Policy-only | 2,048 | **95.02%** | **72.71%** | 94.64 | 2.60 | 13.73 |
| `9200000` | Belief Search | 64 | **96.88%** | **78.13%** | 96.19 | 2.72 | 13.79 |
| `20000` | Policy-only | 2,000 | **94.10%** | **73.00%** | 93.78 | 2.59 | 13.74 |
| `20000` | Belief Search | 64 | **98.44%** | **75.00%** | 97.58 | 2.67 | 13.92 |

- **Policy-Search Convergence**: Policy-only matches Belief Search on **99.1%** of decisions and clears **99.84%** of runs that reach Round 27 (`100%` past Round 8 with Search).
- **Emergent Strategy**: Without hand-crafted rules or turn-count reward shaping, the agent discovered high-tempo burst combos (`~13.7` turns/round, stacking `Blessing`, `Bell of Confusion`, `Heaven or Hell`, and `Double-Fist`) alongside a `Doping` + `Demon's Liver` discard coin engine to fund late-game rerolls.

See **[docs/training-recipe.md](docs/training-recipe.md)** for the full architecture, multi-stage training schedule, calibration diagnostics, and ablations.

---

## Overview

- **Simulator (`pukey-sim`)**: Pure-Rust Challenge Mode simulator driven by `data/*.json` balance tables, paired with an exact analytical belief tracker over hidden drink configurations. See [docs/game-rules.md](docs/game-rules.md) for the complete ruleset.
- **Actor/Critic Network (`pukey-ai`)**: Separate Actor and Critic backbones combining 7-token masked entity self-attention (global state, 3 glass slots, 3 Soul Shop offers) with DeepSeek-style Shared+Soft MoE residual blocks.
- **Inner/Outer 4-Head Critic**: Separates short-horizon tactical combat (`1`-round win × turn speed) from undiscounted long-horizon outcomes (expected remaining rounds cleared via 65-bin HL-Gauss, full-run clear probability, and zero-death clear probability).
- **Belief Expectimax Search (`pukey-ai`)**: Batched multi-ply tactical search, multi-reroll DP, exact discard dominance, and Pareto-undominated Soul Shop subset evaluation with phase-aware KL policy improvement.
- **CUDA & BLAS Acceleration (`pukey-cuda`, `pukey-blas`)**: Custom `nvcc` fused kernels, static CUDA Graphs, 2-stream Actor/Critic PPO (`~95k steps/s` on RTX 4090), BF16 Critic autocast, and a pure-Rust CBLAS (`Accelerate` / `OpenBLAS`) CPU inference engine.

---

## Workspace Layout

```text
pukey-ai/
├── crates/
│   ├── pukey-extract/   # UE5 game data extractor -> data/*.json
│   ├── pukey-sim/       # Pure-Rust 99-round simulator, belief tracker & obs encoder
│   ├── pukey-blas/      # CBLAS FFI bridge (Accelerate / OpenBLAS)
│   ├── pukey-cuda/      # Fused CUDA kernels, CUDA Graphs & pinned async DMA
│   └── pukey-ai/        # Networks, CPU/GPU inference, PPO, Belief Search & PVI
├── data/                # Extracted game balance tables
├── docs/
│   ├── game-rules.md    # Complete 99-Round Challenge Mode rules specification
│   └── training-recipe.md # Reproducible training pipeline, diagnostics & ablations
└── scripts/
    └── torch-cargo      # Cargo wrapper linking tch-rs against the local .venv PyTorch
```

---

## Quick Start

### Setup

Requires Rust `1.95+` (edition `2024`) and [`uv`](https://docs.astral.sh/uv/). On Linux, also install `libopenblas-dev` and the CUDA toolkit (`nvcc`).

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
scripts/torch-cargo build --release --locked --workspace
```

### Test

```sh
scripts/torch-cargo clippy --workspace --all-targets -- -D warnings
scripts/torch-cargo test --workspace -- --test-threads=1
```

### Train & Evaluate

```sh
# 1. Train foundation policy with PPO
scripts/torch-cargo run --release --bin pukey-ai -- train \
  --steps 120000000 --envs 256 --rollout-steps 256 \
  --ent-start 0.03 --ent-end 0.01 --device auto --out-dir checkpoints/ppo

# 2. Improve via AlphaZero Policy+Value Iteration (PVI)
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/ppo/best.ot \
  --iters 16 --policy-episodes 3000 --anchor-episodes 96 --eval-episodes 1024 \
  --lr 8e-5 --device auto --out-dir checkpoints/pvi

# 3. Evaluate (policy or search)
scripts/torch-cargo run --release --bin pukey-ai -- eval \
  --mode policy --model checkpoints/pvi/best.ot \
  --episodes 2000 --device auto --seed 20000

scripts/torch-cargo run --release --bin pukey-ai -- eval \
  --mode search --model checkpoints/pvi/best.ot \
  --episodes 64 --device auto --seed 20000
```

For the full multi-stage training schedule and diagnostic commands (`diagnose`, `--autopsy`, `--trace-from-round`), see [docs/training-recipe.md](docs/training-recipe.md).

---

## License

Licensed under **MIT OR Apache-2.0**.
