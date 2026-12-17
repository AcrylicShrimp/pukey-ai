# pukey-ai

Reinforcement learning and Belief Expectimax Search AI for **PUKEY GODDESS SHOT TRICK** 99-Round Challenge Mode, written in Rust with `tch-rs` (LibTorch).

> Unofficial fan research project for **PUKEY GODDESS SHOT TRICK**. Uses non-generative reinforcement learning and Expectimax search only; `data/*.json` contains clean numeric-only balance and rule tables with zero official dialogue, descriptions, localization, or game assets.

Built on a pure-Rust simulator, decoupled 7-Token Entity-Attention + Shared/Soft MoE Actor/Critic networks, an Inner/Outer 4-head physical Critic trained with pure `1.0 / 0.0` round-clear rewards, custom CUDA kernels & CUDA Graphs, and AlphaZero-style Policy+Value Iteration (PVI).

---

## Results

Trained from scratch on a single RTX 4090 (~2.5 hours total) using PPO followed by Policy+Value Iteration:

| Seed | Agent | Episodes | Clear Rate | Zero-Death | Mean Round | Mean LP | Turns / Round |
|---|---|---:|---:|---:|---:|---:|---:|
| `9200000` (`v8`) | Policy-only | 2,048 | **95.02%** | **72.71%** | 94.64 | 2.60 | 13.73 |
| `9200000` (`v8`) | Belief Search | 64 | **96.88%** | **78.13%** | 96.19 | 2.72 | 13.79 |
| `20000` (`v8`) | Policy-only | 2,000 | **94.10%** | **73.00%** | 93.78 | 2.59 | 13.74 |
| `20000` (`v8`) | Belief Search | 64 | **98.44%** | **75.00%** | 97.58 | 2.67 | 13.92 |
| `20000` (`v9-student`) | Policy-only | 2,000 | **89.95%** | **68.60%** | 89.72 | 2.47 | **11.95** |
| `20000` (`v9-student`) | Track-B Cliff Rescue | 512 | **85.35%** (`57.42%` clean) | — | — | — | 14.32 |
| `20000` (`v9-student`) | Belief Search | 64 | **96.88%** | **79.69%** | 96.00 | **2.73** | 12.05 |

- **Policy-Search Convergence**: Policy-only matches Belief Search on **99.1%** of decisions and clears **99.84%** of runs that reach Round 27 (`100%` past Round 8 with Search).
- **`v9-student` Teacher→Student Distillation**: Trained `TEACHER_512` (`120M` PPO + `48` PVI iters with separated `SnapshotBank` & 9-tree CRN counterfactual twins) and distilled into compact `STUDENT_256` (`85.35%` Track-B Cliff Rescue, `79.69%` Search zero-death, `11.95 t/R`, `20.5%` lower inference latency than Teacher).
- **Emergent Strategy**: Without hand-crafted rules or turn-count reward shaping, the agent discovered high-tempo burst combos (`~11.95–13.7` turns/round, stacking `Blessing`, `Bell of Confusion`, `Heaven or Hell`, and `Double-Fist`) alongside a `Doping` + `Demon's Liver` discard coin engine to fund late-game rerolls.

See **[docs/training-recipe.md](docs/training-recipe.md)** for the full architecture, multi-stage training schedule, calibration diagnostics, and ablations.
Pretrained **`v9-student`** weights (`best.ot` and LibTorch-free `model.pukey`) are available on **[GitHub Releases (`v9-student`)](https://github.com/AcrylicShrimp/pukey-ai/releases/tag/v9-student)** (previous release: **[`v8-champion`](https://github.com/AcrylicShrimp/pukey-ai/releases/tag/v8-champion)**).

---

## In-Game Helper Mod (`PukeyHelper`)

Self-contained **RE-UE4SS (UE 5.8)** mod running the exact Belief Expectimax Search engine directly inside the game process with zero separate server setup:

- **LibTorch-Free Native Engine**: `pukey_helper.dll` runs pure-Rust inference + search on a background thread, loaded cleanly via RE-UE4SS Lua `package.loadlib` without system DLL proxying (`version.dll`, etc.) or unstable Lua C API calls.
- **Strict Fair-Play**: Reads only public player state and the pre-shuffle drink multiset; never inspects hidden post-shuffle glasses or unvisited Soul Shop spots (`0/3 -> 3/3` scan gating, `F7` for partial override).
- **Transparent HUD Overlay**: Renders the 4-Head evaluation bar, Top-3 actions, per-glass Bayesian belief probabilities, and Soul Shop bundle recommendations via a click-through layered Win32 window hosted directly inside `pukey_helper.dll` (`F8` toggle HUD, `F7` force shop advise, `F9` diagnostics log).

See **[mods/ue4ss/PukeyHelper/INSTALL.md](mods/ue4ss/PukeyHelper/INSTALL.md)** for setup instructions.

---

## Overview

- **Simulator (`pukey-sim`)**: Pure-Rust Challenge Mode simulator using clean numeric-only balance tables (`data/*.json`), paired with an exact analytical belief tracker over hidden drink configurations. See [docs/game-rules.md](docs/game-rules.md) for the complete ruleset.
- **Inference, Search & Advisor Engine (`pukey-engine`)**: LibTorch-free pure-Rust CPU inference, Belief Expectimax Search (`SearchBackend` unifying CPU & CUDA-Graph inference), `.pukey` weight codec, and stateful Fair-Play `AdvisorSession`.
- **In-Game Helper DLL & Verifier (`pukey-helper`)**: Windows `cdylib` (`pukey_helper.dll`) loaded by RE-UE4SS Lua plus `pukey-helper-sim` verifying 100% Fair-Play action parity against direct search.
- **Actor/Critic Network & Training (`pukey-ai`)**: Separate Actor and Critic backbones combining 7-token masked entity self-attention (global state, 3 glass slots, 3 Soul Shop offers) with DeepSeek-style Shared+Soft MoE residual blocks, trained via PPO + AlphaZero PVI over the 4-head Inner/Outer Critic.
- **CUDA & BLAS Acceleration (`pukey-cuda`, `pukey-blas`)**: Custom `nvcc` fused kernels, static CUDA Graphs, 2-stream Actor/Critic PPO (`~95k steps/s` on RTX 4090), BF16 Critic autocast, CBLAS (`Accelerate` / `OpenBLAS`), and a pure-Rust tiled FMA fallback (`fallback.rs`) for Windows.

---

## Workspace Layout

```text
pukey-ai/
├── crates/
│   ├── pukey-extract/   # UE5 game data extractor -> data/*.json
│   ├── pukey-sim/       # Pure-Rust 99-round simulator, belief tracker & obs encoder
│   ├── pukey-blas/      # CBLAS FFI bridge (Accelerate / OpenBLAS) + pure-Rust fallback
│   ├── pukey-engine/    # Pure-Rust CPU inference, Belief Search & Fair-Play advisor
│   ├── pukey-helper/    # LibTorch-free Windows cdylib (pukey_helper.dll) & parity CLI
│   ├── pukey-cuda/      # Fused CUDA kernels, CUDA Graphs & pinned async DMA
│   └── pukey-ai/        # Actor/Critic networks, GPU eval server, PPO, PVI & export
├── mods/
│   └── ue4ss/PukeyHelper/ # RE-UE4SS (UE 5.8) Lua mod + HUD overlay & install guide
├── data/                # Clean numeric-only game balance & rule tables
├── docs/
│   ├── game-rules.md    # Complete 99-Round Challenge Mode rules specification
│   └── training-recipe.md # Reproducible training pipeline, diagnostics & ablations
└── scripts/
    └── torch-cargo      # Cargo wrapper linking tch-rs against the local .venv PyTorch
```

---

## Quick Start

### Setup

Requires the latest stable Rust (edition `2024`) and [`uv`](https://docs.astral.sh/uv/). On Linux, also install `libopenblas-dev` and the CUDA toolkit (`nvcc`).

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

# 4. Export pure-Rust .pukey weights & verify Fair-Play helper parity
scripts/torch-cargo run --release --bin pukey-ai -- export-weights \
  --model checkpoints/pvi/best.ot --out model.pukey

target/release/pukey-helper-sim --model model.pukey --episodes 3 --seed 20000
```

For the full multi-stage training schedule and diagnostic commands (`diagnose`, `--autopsy`, `--trace-from-round`), see [docs/training-recipe.md](docs/training-recipe.md).

---

## License

Licensed under **MIT OR Apache-2.0**.
