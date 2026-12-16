# pukey-ai

High-performance Rust + `tch-rs` (LibTorch) reinforcement learning and Belief Expectimax Search AI for **PUKEY GODDESS SHOT TRICK** 99-Round Challenge Mode (`DA_GameLevel_05`, Lv.1 -> Lv.20, no tip-based round skipping).

Built on a 100% binary-verified pure-Rust simulator (`unsafe_code = "forbid"`), decoupled 7-Token Entity-Attention + Shared+Soft MoE Actor/Critic networks, an **Inner/Outer 4-head physical Critic** with **zero shaped rewards or shop heuristics**, custom `nvcc` CUDA kernels & CUDA Graphs, and AlphaZero Policy+Value Iteration (PVI) with Uniform Exploring Starts and round-uniform stratified training.

---

## Headline Results (`v8` Champion — `checkpoints/v8_long_pvi3/best.ot`)

Trained from scratch on 1x RTX 4090 (`120M PPO` -> 3x `16-iter` Large-Batch PVI, ~2.5h training time) with **pure `1.0 / 0.0` round-clear rewards and zero shop heuristics**:

| Evaluation Set (`Full Binary Rules`) | Agent | Episodes | Clear Rate | Zero-Death Rate | Mean Round | Mean LP | Turns / Round |
|---|---|---:|---:|---:|---:|---:|---:|
| **Held-Out `--seed 9200000`** | **Policy-only** (`7.95s` GPU) | 2,048 | **95.02%** (`1,946/2,048`) | **72.71%** (`1,489/2,048`) | **94.64** | **2.601** | **13.73** |
| **Held-Out `--seed 9200000`** | **Belief Search** (`61.4s` GPU) | 64 | **96.88%** (`62/64`) | **78.13%** (`50/64`) | **96.19** | **2.719** | **13.79** |
| **Unseen `--seed 20000`** | **Policy-only** (`8.89s` GPU) | 2,000 | **94.10%** (`1,882/2,000`) | **73.00%** (`1,460/2,000`) | **93.78** | **2.592** | **13.74** |
| **Unseen `--seed 20000`** | **Belief Search** (`63.1s` GPU) | 64 | **98.44%** (`63/64`) | **75.00%** (`48/64`) | **97.58** | **2.672** | **13.92** |

- **Critic Calibration (`diagnose`, 256 eps on `--seed 9200000`)**: Remaining-Rounds `RemR` Explained Variance **`+0.983`** (`mae = 0.31R`), Round-Win Brier **`0.0027`**, Full-Clear Brier **`0.0021`** (`R1–8 C Brier = 0.0322`, `R81–99 C Brier = 0.0000`), Zero-Death `ND` Brier **`0.0549`**.
- **Policy-vs-Search Alignment (32 eps, 235,128 decisions)**: Overall disagreement **`0.9%`** (`kl = 0.000`; `TrickPhase = 0.4%`, `BoardReroll = 0.1%`, `DiscardExcess = 0.1%`, `FamRuleSuggest = 0.1%`, `SoulShop = 3.9%`).
- **Late-Game Invincibility (`--seed 20000`)**:
  - **Search (`64 eps`)**: **`100.0%` (`63/63`)** clear rate past Round 8, **`0/64`** timeouts, **`0/64`** `Cool Off` self-destructs, `mean_final_coins = 896.1`.
  - **Policy (`2,000 eps`)**: **`99.84%` (`1,882/1,885`)** clear rate past Round 26 (`0` deaths in `R27–53`, **`1,882/1,882` Lv.20**), **`0/2,000`** timeouts (`cool_off_3 = 2/2,000`), `mean_final_coins = 881.6` (`933.7` among clears).
- **Emergent Fast-Kill + Infinite-Coin Meta**: Without any reward shaping for turn count or shop heuristics, the agent discovered a **high-tempo `13.7 t/R` kill-combo + `Doping -> Demon's Liver` economy** — stacking multi-`Blessing` (`36.9%` of lethal turns) + `Bell of Confusion` + `Heaven or Hell (Hell)` + `Double-Fist` (`43.1` avg kill-turn damage vs `9.2` setup turns, max `126` 1-turn damage, up to `125x` glass multiplier) while discarding excess `Demon's Liver Lv.3/4` cards (`~1,074/run`) to fund `100.0%` `Femme's Blessing` (`9,224/9,224`) and `97.9%` `Demon's Decree` (`57,775/58,994`) rerolls.

For the full multi-stage training pipeline, hyperparameters, and controlled ablations, see **[docs/training-recipe.md](docs/training-recipe.md)**.

---

## Workspace Structure

```text
pukey-ai/
├── crates/
│   ├── pukey-extract/   # UE5.8 IoStore (.utoc/.ucas) & PE reflection extractor -> data/*.json
│   ├── pukey-sim/       # Pure-Rust binary-verified 99-round simulator, analytical belief tracker & obs encoder
│   ├── pukey-blas/      # Isolated CBLAS FFI bridge (Accelerate on macOS / OpenBLAS on Linux)
│   ├── pukey-cuda/      # Custom nvcc fused kernels, CUDA Graphs, BF16 autocast & pinned async DMA
│   └── pukey-ai/        # 7-Token Soft-MoE Actor/Critic, CpuNet, PPO, Belief Expectimax, MCTS & PVI distill
├── data/                # Extracted game balance tables (drinks, tricks, souls, fam rules, XP/round curves)
├── docs/
│   ├── game-rules.md    # Complete reverse-engineered UE5.8 game rules & state-machine specification
│   └── training-recipe.md # Reproducible v8 training recipe, architecture notes & empirical progression
└── scripts/
    └── torch-cargo      # Cargo wrapper linking tch-rs against the local .venv PyTorch runtime
```

---

## Key Technical Highlights

- **Binary-Verified Pure-Rust Simulator (`pukey-sim`)**: Exact UE5.8 Challenge Mode mechanics including persistent `Cool Off` max-alcohol decay, post-`Cheer` `Doping` queues, escalating per-turn board reroll costs, `Femme's Blessing` actual turn-delta comparison with immediate bust checks, simultaneous double-bust Draw rematches preserving max-alcohol penalties, `Double`/`Triple` coin & `Trick Tax` multipliers, and deferred `Double-Fist`/`Bell` rolls with zero information leakage.
- **Zero Shaped Rewards (`v8` Hard Cutover)**: `step().reward` is strictly `1.0` on round clear and `0.0` otherwise (`ROUND_TURN_GAMMA = 0.995` intra-round turn speed only). No arbitrary terminal bonuses, milestone rewards, or shop heuristics.
- **Decoupled 7-Token Entity-Attention + Shared+Soft MoE (`model.rs`, `cpu_infer.rs`)**:
  - Separate `actor_vs` and `critic_vs` backbones (`HIDDEN_DIM = 256`, 4-head masked entity self-attention over `3` glass slots + `3` Soul Shop offers + global token, 2 DeepSeek-style Shared+Soft MoE residual blocks with `MOE_EXPERTS = 4` x `64`-dim L2-normalized softmax specialists).
  - **4 Pure Physical Critic Heads** (`CRITIC_HEAD_HIDDEN = 128`):
    1. **`v_rounds`**: 65-bin HL-Gauss distributional expectation over undiscounted (`gamma = 1.0`) remaining rounds cleared (`[0.0, 99.0]`)
    2. **`v_round`**: 1-round win x turn-speed (`0.995^rem_turns`, resetting cleanly at each round boundary/bust)
    3. **`p_clear`**: Full-run probability `P(clear Round 99)`
    4. **`p_nd`**: Non-saturated long-horizon probability `P(clear Round 99 with zero further busts)`
- **Unified Belief Expectimax Search (`search.rs`)**:
  - Analytical world enumeration, 4-ply batched `TrickPhase` frontier expansion, adaptive Turn `t+1` danger/Doping lookahead, multi-reroll DP, `DiscardExcess` mandatory-discard dominance, Pareto-undominated `SoulShop` subset credit assignment across all rounds `1..=99`, and phase-aware KL policy improvement (`KL_TAU_COMBAT = 2.0`, `KL_TAU_MACRO = 3.0`).
- **CUDA & CPU Acceleration (`pukey-cuda`, `pukey-blas`)**:
  - Custom `nvcc` fused kernels (`build_tokens`, 7-token attention, entity pool+cat, MoE gate+SiLU, masked residual norm, actor hierarchical `log_softmax`, `float4` critic pack), static CUDA Graph replay, 2-stream Actor||Critic PPO (`~95k steps/s` on RTX 4090), BF16 Critic autocast, sync-free `FlatAdamW`, double-buffered pinned DMA, and 2-deep idle-dispatch `GpuEvalServer`.
  - Pure-Rust lock-free `CpuNet` backed by `pukey-blas` CBLAS `sgemm_nt` (`Accelerate` / `OpenBLAS`) + AVX2/NEON `fast_exp_f32` kernels.
- **Unbiased Calibration & Distillation (`train.rs`, `distill.rs`)**:
  - **Uniform Exploring Starts**: 20% of PVI policy episodes inject one uniform non-greedy legal action at a random target round before returning to greedy play, capturing post-perturbation counterfactual MC suffixes (`t >= t* + 1`).
  - **Round-Uniform Sampling**: Round-uniform stratified MC refit (Critic) and 3-pool stratified Actor distillation (`45%` DAgger combat / `45%` round-uniform Anchor combat / `10%` round-uniform DAgger+Anchor SoulShop).

---

## Quick Start

### 1. Environment Setup (macOS Apple Silicon / Linux RTX 4090)

Requires Rust `1.95+` (edition `2024`) and [`uv`](https://docs.astral.sh/uv/). On Linux, install `libopenblas-dev` (`pukey-blas`) and CUDA toolkit (`nvcc` for `pukey-cuda`).

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
scripts/torch-cargo build --release --locked --workspace
```

### 2. Run Validation & Tests

```sh
cargo fmt --all
scripts/torch-cargo clippy --workspace --all-targets -- -D warnings
scripts/torch-cargo test --workspace -- --test-threads=1
```

*(On Linux servers without `.ucas`/`.utoc` game assets or `clang` for `pukey-extract`, pass `--exclude pukey-extract` to `clippy`/`test`.)*

### 3. Train & Distill from Scratch (RTX 4090 Full Recipe, ~2.5h total)

```sh
# Stage 1: From-scratch Inner/Outer PPO (120M steps, ~24 min on RTX 4090 at ~95k s/s)
scripts/torch-cargo run --release --bin pukey-ai -- train \
  --steps 120000000 --envs 256 --rollout-steps 256 --device cuda \
  --lr 3e-4 --ent-start 0.03 --ent-end 0.01 \
  --eval-every 50 --eval-episodes 256 --seed 42 \
  --out-dir checkpoints/v8_long_ppo

# Stage 2: Large-Batch PVI Part 1 (16 iters, ~38 min on RTX 4090)
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/v8_long_ppo/best.ot \
  --iters 16 --policy-episodes 3000 --anchor-episodes 96 --eval-episodes 1024 \
  --lr 8e-5 --device cuda --seed 401 \
  --out-dir checkpoints/v8_long_pvi

# Stage 3: Large-Batch PVI Part 2 (16 iters, ~45 min on RTX 4090)
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/v8_long_pvi/best.ot \
  --iters 16 --policy-episodes 2800 --anchor-episodes 128 --eval-episodes 1024 \
  --lr 5e-5 --device cuda --seed 501 \
  --out-dir checkpoints/v8_long_pvi2

# Stage 4: Large-Batch PVI Polish (16 iters, ~45 min on RTX 4090 -> 95.02% Policy / 96.88%-98.44% Search)
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/v8_long_pvi2/best.ot \
  --iters 16 --policy-episodes 2800 --anchor-episodes 128 --eval-episodes 1024 \
  --lr 2.5e-5 --device cuda --seed 601 \
  --out-dir checkpoints/v8_long_pvi3
```

### 4. Evaluate, Diagnose & Trace

```sh
# Evaluate policy (unseen seed 20000, full tactical autopsy)
scripts/torch-cargo run --release --bin pukey-ai -- eval \
  --mode policy --model checkpoints/v8_long_pvi3/best.ot \
  --episodes 2000 --device auto --seed 20000 --autopsy

# Evaluate Belief Expectimax Search
scripts/torch-cargo run --release --bin pukey-ai -- eval \
  --mode search --model checkpoints/v8_long_pvi3/best.ot \
  --episodes 64 --device auto --seed 20000 --autopsy

# Watch turn-by-turn gameplay trace on a single seed
scripts/torch-cargo run --release --bin pukey-ai -- eval \
  --mode search --model checkpoints/v8_long_pvi3/best.ot \
  --episodes 1 --device auto --seed 20000 --trace-from-round 90

# Critic calibration, MoE routing & Policy-vs-Search disagreement diagnostics
scripts/torch-cargo run --release --bin pukey-ai -- diagnose \
  --model checkpoints/v8_long_pvi3/best.ot \
  --episodes 256 --search-episodes 32 --device auto --seed 9200000
```

---

## Disclaimer & License

- This repository is an independent research project and does **not** distribute game binaries or proprietary assets (`bin/` and trained `.ot` checkpoints are gitignored).
- Licensed under **MIT OR Apache-2.0**.
