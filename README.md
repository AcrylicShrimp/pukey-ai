# pukey-ai

High-performance Rust + `tch-rs` (LibTorch) reinforcement learning and Belief Expectimax Search AI for **PUKEY GODDESS SHOT TRICK** 99-Round Challenge Mode (`DA_GameLevel_05`, Lv.1 -> Lv.20, no tip-based round skipping).

Built on a 100% binary-verified pure-Rust simulator (`unsafe_code = "forbid"`), decoupled Entity-Attention Actor/Critic networks, and AlphaZero Policy+Value Iteration (PVI) with dynamic round-balanced downsampling.

---

## Headline Results (Unseen `--seed 20000`, Full Binary Rules)

| Agent (`v4` Champion) | Episodes | Clear Rate | Zero-Death Rate | Mean Round | Mean LP | Post-Early Survival |
|---|---:|---:|---:|---:|---:|---|
| **Policy-only** (pure neural net, ~215k steps/s) | 2,000 | **85.10%** | **65.15%** | 85.72 | 2.33 | **99.65%** (`R27->99`: `1,702/1,708`, `R54->80`: `100%`) |
| **Belief Expectimax Search** (4-ply + KL-PI) | 40 | **87.50%** | **77.50%** | 87.78 | 2.53 | **100.0%** (`R17->99`: `35/35`, `88.6%` Zero-Death among clears, avg LP **2.89 / 3.00**) |

- **Critic Calibration (200 unseen eps)**: Explained Variance **`+0.673`**, Brier **`0.0538`**, BCE **`0.2587`** (`R81–99` Brier **`0.0298`**).
- **Zero timeouts (`0/2,000`) & zero `Cool Off` self-destructs (`0/2,000`)**.
- **Emergent Meta Discovery**: Once `Cool Off`'s permanent run-wide max-alcohol penalty was faithfully implemented from the game binary, the RL agent autonomously abandoned `Cool Off` and discovered a **`Beelzebourbon -> Doping Lv.4`** economy — drawing 10–30+ `Demon's Liver` cards per cast to maintain `-24` intoxication immunity while discarding excess copies for `+20` coins each (`960+` coins continuously) to reroll lethal Fam rules (`Femme's Blessing` `95.4%`, `Demon's Decree` `93.4%`).

For the full multi-stage training pipeline, hyperparameters, and controlled ablations, see **[docs/training-recipe.md](docs/training-recipe.md)**.

---

## Workspace Structure

```text
pukey-ai/
├── crates/
│   ├── pukey-extract/   # UE5.8 IoStore (.utoc/.ucas) & PE reflection extractor -> data/*.json
│   ├── pukey-sim/       # Pure-Rust binary-verified 99-round simulator, analytical belief tracker & obs encoder
│   └── pukey-ai/        # Decoupled Entity-Attention Actor/Critic, micro-tiled CpuNet, PPO, Belief Expectimax & PVI distill
├── data/                # Extracted game balance tables (drinks, tricks, souls, fam rules, XP/round curves)
├── docs/
│   ├── game-rules.md    # Complete reverse-engineered UE5.8 game rules & state-machine specification
│   └── training-recipe.md # Reproducible training recipe, architecture notes & empirical ablations
└── scripts/
    └── torch-cargo      # Cargo wrapper linking tch-rs against the local .venv PyTorch runtime
```

---

## Key Technical Highlights

- **Binary-Verified Pure-Rust Simulator (`pukey-sim`)**: Exact UE5.8 Challenge Mode mechanics including permanent `Cool Off` max-alcohol decay, post-`Cheer` `Doping` queues, escalating per-turn board reroll costs, `Femme's Blessing` actual turn-delta comparison with immediate bust checks, simultaneous double-bust Draw rematches preserving max-alcohol penalties, `Double`/`Triple` coin & `Trick Tax` multipliers, and deferred `Double-Fist`/`Bell` rolls with zero information leakage.
- **Decoupled Entity-Attention Actor & Critic (`model.rs`, `cpu_infer.rs`)**:
  - Separate `actor_vs` and `critic_vs` backbones (`HIDDEN_DIM = 256`, 4-head masked entity self-attention over glass slots and Soul Shop offers) with zero shared parameters to eliminate value-gradient interference.
  - 65-bin **HL-Gauss** distributional value head (`[-60, 124]`) + calibrated **Zero-Death** survival probability head (`P_nodeath`).
  - Lock-free micro-tiled pure-Rust `CpuNet` mirrored from LibTorch weights for fast Rayon-parallelized rollouts and batched search leaf evaluation.
- **Belief Expectimax Search (`search.rs`)**:
  - Analytical world enumeration + 4-ply batched frontier trick search + multi-reroll DP + exact `DiscardExcess` mandatory-discard dominance (`count > hand_limit`).
  - Phase-aware KL-regularized policy improvement (`KL_TAU_COMBAT = 2.0`, `KL_TAU_MACRO = 3.0`) with symmetry-pooled class priors.
- **Dynamic Round-Balanced RL & PVI (`train.rs`, `distill.rs`)**:
  - PPO with round-aware GAE, phase-normalized advantages, Crisis Replay, and dynamic `p75` bust-cliff prefix runs with exact Critic value bootstrapping on truncation.
  - AlphaZero PVI with **Policy Evaluation before Policy Improvement**, dynamic per-round Critic downsampling (`base_cap = p25(N_r)`, `MAX_ROUND_REPEAT = 2`), and dynamic `p75` cliff Search anchors.

---

## Quick Start

### 1. Environment Setup (macOS Apple Silicon / Linux)

Requires Rust `1.95+` (edition `2024`) and [`uv`](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
scripts/torch-cargo build --release --locked --workspace
```

### 2. Run Validation & Tests

```sh
cargo fmt --all
scripts/torch-cargo clippy --workspace --all-targets -- -D warnings
scripts/torch-cargo test --workspace
```

### 3. Train & Distill from Scratch

```sh
# Stage 1: From-scratch PPO (12M steps, MPS or CPU)
scripts/torch-cargo run --release --bin pukey-ai -- train \
  --steps 12000000 --envs 128 --rollout-steps 256 \
  --device auto --out-dir checkpoints/challenge_ppo

# Stage 2: AlphaZero Policy+Value Iteration distillation
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/challenge_ppo/best.ot \
  --iters 6 --policy-episodes 800 --anchor-episodes 10 \
  --device auto --out-dir checkpoints/challenge_pvi
```

### 4. Evaluate, Diagnose & Trace

```sh
# Evaluate policy with full tactical autopsy
scripts/torch-cargo run --release --bin pukey-ai -- eval \
  --mode policy --model checkpoints/challenge_pvi/best.ot \
  --episodes 2000 --seed 20000 --autopsy

# Evaluate Belief Expectimax Search
scripts/torch-cargo run --release --bin pukey-ai -- eval \
  --mode search --model checkpoints/challenge_pvi/best.ot \
  --episodes 40 --seed 20000 --autopsy

# Watch turn-by-turn gameplay trace on a single seed
scripts/torch-cargo run --release --bin pukey-ai -- eval \
  --mode search --model checkpoints/challenge_pvi/best.ot \
  --episodes 1 --seed 20000 --trace-from-round 90

# Critic calibration & Policy-vs-Search disagreement diagnostics
scripts/torch-cargo run --release --bin pukey-ai -- diagnose \
  --model checkpoints/challenge_pvi/best.ot --episodes 200 --seed 20000
```

---

## Disclaimer & License

- This repository is an independent research project and does **not** distribute game binaries or proprietary assets (`bin/` and trained `.ot` checkpoints are gitignored).
- Licensed under **MIT OR Apache-2.0**.
