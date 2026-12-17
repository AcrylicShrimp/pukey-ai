# Training Recipe & Engineering Notes (`v9` Teacher-to-Student Inner/Outer Architecture)

This document records the complete, reproducible architecture, search formulation, CUDA/BLAS acceleration stack, multi-stage training & distillation pipeline, and empirical evaluations for training the **PUKEY GODDESS SHOT TRICK** 99-Round Challenge Mode AI (`pukey-ai`) and exporting the `STUDENT_256` binary for `PukeyHelper` (`pukey_v9.pukey`).

All evaluation metrics below are measured under the full binary-verified Challenge Mode rules (`DA_GameLevel_05`, Lv.1 -> Lv.20 XP progression, Soul Shop purchases & trick upgrades, tip-based round skipping disabled) on held-out seeds (`--seed 9200000` / `9300000` / `20000`) and the fixed 512-snapshot Track-B Cliff Benchmark (`--seed 9200001`). See [docs/game-rules.md](game-rules.md) for the exact UE5.8 binary specification.

---

## 1. Environment & Pure Physical Reward Formulation (`pukey-sim`)

- **Simulator**: Pure-Rust, zero-`unsafe`, binary-verified implementation (`crates/pukey-sim/src/state.rs`) loaded strictly from `data/*.json` tables.
- **Exact Belief Tracker** (`crates/pukey-sim/src/belief.rs`): Analytical, particle-free distribution over consistent hidden drink worlds (`consistent_worlds`), updated on `Check`, `Heaven or Hell`, and `Cheer` observations with zero information leakage (deferred `Double-Fist` and `Bell of Confusion` RNG rolls at `Cheer` resolution).
- **Observation (`OBS_DIM = 398`)** (`crates/pukey-sim/src/obs.rs`):
  - `GLOBAL_DIM = 182`: player/Fam alcohol & max-alcohol ratios, persistent `Cool Off` max-alcohol penalty, clean Win-Shop next-round Fam projections, round/milestone/LP/XP/level/coins/hand counts/trick ranks/unlocked drinks/active Fam rules/pending turn effects.
  - `3 × SLOT_DIM (24) = 72`: per-glass intact/opened/first-pick flags, exact analytical drink belief distribution, expected alcohol deltas, exact bust/kill/draw probabilities.
  - `3 × OFFER_DIM (48) = 144`: per-SoulShop offer presence, cost, affordability, soul category, unlocked drink/trick target embeddings.
- **Action Space (`NUM_ACTIONS = 48`)** (`crates/pukey-sim/src/action.rs`):
  - Board reroll (`AcceptBoard`, `RerollBoard`), trick phase (`EndTrickPhase`, untargeted & slot-targeted active tricks including `Heaven or Hell` Water/Hell choice), glass selection (`0..3`), card-type excess discard, Fam rule suggest (`AcceptFamRule`, `ChangeFamRule`), Soul Shop (`BuySoulOffer(0..3)`, `LeaveSoulShop`).
- **Pure Physical Transition Rewards (Zero Shaped Rewards)**:
  - `step().reward` and `transition_round_reward()` return strictly **`1.0` when `round_cleared` else `0.0`** (`gamma = 1.0` across rounds).
  - Intra-round turn-speed discounting uses **`ROUND_TURN_GAMMA = 0.99`** per turn strictly within the current round (resetting on every round boundary or bust).
  - Every heuristic shaped reward (`+2/+4/-4/+40/-35`, `GAMMA_INTRA`, `GAMMA_ROUND`) was deleted in the `v8` hard cutover.

---

## 2. Multi-Arch Network Architecture (`ModelArch`) & Inner/Outer 4-Head Critic (`crates/pukey-engine/src/lib.rs`, `crates/pukey-ai/src/model.rs`)

### Decoupled Actor & Critic Backbones with Parameterized `ModelArch`
Actor (`actor_vs`) and Critic (`critic_vs`) share **zero parameters** and use independent grouped `FlatAdamW` optimizers (`eps = 1e-5`, `wd = 1e-4` on 2D weights only, `0.0` on biases and LayerNorm). `ModelArch` parameterizes two verified presets across LibTorch, fused CUDA kernels, `CpuNet`, and `.pukey` files:
- **`TEACHER_512`** (`hidden_dim = 512`, `entity_dim = 128`, `attn_heads = 8`, `head_dim = 16`, `token_ffn_dim = 256`, `entity_head_hidden = 128`, `critic_head_hidden = 256`, `moe_experts = 4`, `moe_expert_dim = 128`, `trunk_in_dim = 822`, `moe_total_dim = 1024`): used for PPO -> AlphaZero PVI exploration & plasticity on RTX 4090.
- **`STUDENT_256`** (`hidden_dim = 256`, `entity_dim = 64`, `attn_heads = 4`, `head_dim = 16`, `token_ffn_dim = 128`, `entity_head_hidden = 64`, `critic_head_hidden = 128`, `moe_experts = 4`, `moe_expert_dim = 64`, `trunk_in_dim = 502`, `moe_total_dim = 512`): distilled stationary target exported to the exact `6,163,888`-byte standalone `.pukey` file (`pukey_v9.pukey`) for `PukeyHelper` live CPU inference.
- Checkpoints store `Int64[8]` `__arch__` metadata tensors validated prior to model allocation; legacy metadata-less checkpoints are rejected cleanly without shape heuristics.

### 7-Token Entity-Attention + Shared+Soft Residual MoE Trunk
- **7-Token Masked Entity Self-Attention**:
  - Encodes `1` global token + `3` glass slot tokens + `3` Soul Shop offer tokens into `entity_dim` (`64` or `128`) tokens with masked `attn_heads` (`4` or `8`, `head_dim = 16`, `token_ffn_dim = 128` or `256`) pre-norm attention and masked mean/max pooling into `trunk_in_dim = GLOBAL_DIM (182) + 5 × entity_dim`.
- **Shared+Soft Residual MoE Trunk (`MoeResBlock`, 2 blocks)**:
  - Always-on `hidden_dim` (`256` or `512`) shared path concatenated with `moe_experts = 4` x `moe_expert_dim` (`64` or `128`) continuous L2-normalized softmax specialists (`moe_total_dim = 512` or `1024`) inside a single fused `fc1`/`fc2` projection.
- **Actor Policy Head**: Factorized hierarchical masked log-softmax over phase action families, pairing global trunk logits with entity-specific slot/offer cross-scoring (`entity_head_hidden = 64` or `128`). Two-stage greedy decoding (`select_greedy_action`) picks the highest-probability action family, then the best slot/offer within it.
- **4-Head Inner/Outer Critic (`critic_head_hidden = 128` or `256`)**:
  1. **`v_rounds`**: 65-bin **HL-Gauss** distributional expectation (`VALUE_MIN = 0.0`, `VALUE_MAX = 99.0`, `BIN_WIDTH = 1.546875`, `HL_GAUSS_SIGMA = 0.75 * BIN_WIDTH`) over undiscounted (`gamma = 1.0`) remaining rounds cleared.
  2. **`v_round`**: Binary-cross-entropy logit predicting 1-round win x turn-speed (`0.99^(win_turn - eff_turn)` on round clear, `0.0` on bust/loss). Isolates low-variance tactical combat & speed from multi-round survival noise.
  3. **`p_clear`**: Full-run probability `P(clear Round 99)` from the current state.
  4. **`p_nd`**: Non-saturated long-horizon probability `P(clear Round 99 with zero FURTHER busts from the current state)`. Remains informative across `R19..R99` even when `p_clear` approaches `100%`.

---

## 3. Inference & CUDA/BLAS Acceleration Stack (`pukey-blas`, `pukey-cuda`, `gpu_eval.rs`)

- **Linux RTX 4090 CUDA Acceleration (`crates/pukey-cuda`, `gpu_eval.rs`, `optim.rs`, `train.rs`)**:
  - **Parameterized Fused `nvcc` Kernels** (`kernels.cu`): templated `(64,4)` (`STUDENT_256`), `(128,8)` (`TEACHER_512`), and `(128,4)` plus generic fallbacks for `build_tokens`, 7-token attention (`attn7`), masked entity pool+cat (`entity_pool_cat`), MoE gate+SiLU (`moe_gate_silu`), masked residual LayerNorm (`residual_mask`), hierarchical actor masked `log_softmax` (`actor_heads_lsm`), and vectorized `critic_pack_kernel`.
  - **Zero-Sync Training Graphs & Pinned H2D DMA**: `FlatAdamW` packs tensor updates with GPU tensor-scalar schedules inside `CudaGraph`. PPO overlaps FP32 Actor and BF16 Critic graphs, gathers MC rollout rings in parallel across Rayon workers directly into persistent `PinnedF32Buf` / `PinnedBoolBuf` staging chunks, and auto-caps Rayon threads across nested/multi-mount Linux cgroups.
  - **Synchronous Direct `GpuEvalServer` Eval**: Bucketed CUDA Graphs (`[16, 64, 128, 256, 512, 1024, 2048]`) + fused `WithFull(256)` Actor||Critic graph execute Track-A and Track-B evaluations directly on GPU (`~6.5x` faster eval vs the removed background CPU eval pool, lifting `TEACHER_512` `2M`-step PPO throughput from `34,333` to `61,083` (`+77.9%`) and sustaining `65,141 steps/s` over full `120M` PPO runs on RTX 4090).
- **CPU / macOS Parity (`crates/pukey-engine/src/cpu_infer.rs`, `crates/pukey-blas`)**:
  - Isolated CBLAS `sgemm_nt` bridge (`Accelerate.framework` on macOS, `libopenblas` on Linux) + vectorized `fast_exp_f32` + TLS-safe `CpuNet` supporting both `STUDENT_256` and `TEACHER_512`, verified against LibTorch and CUDA Graph outputs (`max_diff = 0.000e0` on `pukey_v9.pukey`).

---

## 4. Belief Expectimax Search (`crates/pukey-engine/src/search.rs`)

Search performs exact belief-weighted Expectimax across all 6 phases with **zero hardcoded round cutoffs or Soul Shop heuristics**:
- **`SelectGlass`**: Exact world enumeration + deferred `Double-Fist`/`Bell` proc branching.
- **`TrickPhase`**: 4-ply iterative batched frontier expansion (`MAX_TRICK_ROOT_EXTRA_PLIES = 3`, `MAX_TRICK_FRONTIER_PER_PLY = 48`), backed by `LeafCache` (128-bit observation hash for Critic leaves and `(obs, mask)` hash for Actor priors).
- **Adaptive Turn `t+1` Lookahead**: Pure state-based gate (`lp == 0`, pending `Doping` livers, player/Fam bust danger, or `Doping` combo range) expands stratified next-turn `BoardReroll`/`FamRuleSuggest` frontiers.
- **`BoardReroll` / `FamRuleSuggest`**: 2-step multi-reroll DP over 4-pattern stratified boards and analytical top-6 `ChangeFamRule` proposals with 2-ply trick lookahead.
- **`DiscardExcess`**: Exact **Mandatory-Discard Dominance** (`count > hand_limit` discarded in O(1)) or exact kept-multiset enumeration (`MAX_KEPT_MULTISETS = 64`) with next-turn danger lookahead.
- **`SoulShop`**: Evaluates all valid purchase subsets (`<= 8`) uniformly across all rounds `1..=99` against next-round stratified boards, assigning credit via **Pareto-undominated subset dominance** (a multi-buy subset `S` only credits slots if `U(S) > max_{T ⊂ S} U(T)`, eliminating parasitic credit-stealing onto weak Common offers).

### Decision Objective & Phase-Aware KL Policy Improvement
Each tree node propagates `(bust, v_round, v_rounds, p_clear, p_nd)` (`BustLeaf` enforces `v_round = 0.0` and `p_nd = 0.0`; `Terminal { cleared: true }` sets `p_clear = 1.0`, `p_nd = 1_{total_busts == root_busts}`):

```text
U(a) = W_ROUND * v_round(a) + W_ROUNDS * v_rounds(a) + W_CLEAR * p_clear(a) + W_ND * p_nd(a) - w_bust(lp) * bust(a)

Weights: W_ROUND = 5.0, W_ROUNDS = 0.5, W_CLEAR = 25.0, W_ND = 6.0
         w_bust(lp) = W_BUST_FATAL (100.0) if lp == 0 else W_BUST_NONFATAL (2.0)

pi*(a) ∝ pi_0(a) * exp(U(a) / tau(phase))
best_act = argmax_a (U(a) / tau(phase) + log pi_0(class(a)))
```

- Symmetry-equivalent glass actions share pooled `logsumexp` class priors, preventing spurious disagreement flags.
- **Phase-aware temperature**: `KL_TAU_COMBAT = 2.0` (`TrickPhase`, `SelectGlass`) and `KL_TAU_MACRO = 3.0` (`SoulShop`, `BoardReroll`, `DiscardExcess`, `FamRuleSuggest`).

---

## 5. Reproducible `v9` Teacher-to-Student Pipeline (`1x RTX 4090`, ~2h 28m Total)

### Prerequisites
```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
scripts/torch-cargo build --release --locked --workspace
```

### Track-B Cliff Benchmark & Legal 3-Layer `SnapshotBank` + 9-Tree CRN Twins
- **Track-B Cliff Benchmark** (`crates/pukey-ai/src/snapshot_bank.rs`): build a fixed 512-snapshot non-terminal rescue suite (`build-cliff-bench --count 512 --seed 9200001`, covering `R1-9=155, R10-25=49, R26-55=250, R56-98=58`).
- **Legal 3-Layer `SnapshotBank`** (`--snapshot-mode v9`): replaces synthetic heuristics with genuine reachable snapshots persisted in `snapshot_bank.jsonl`:
  1. `RecentCrisis` (cap `2,048`, internal monotonic clock + `RECENT_CRISIS_TTL = 20`),
  2. `MilestoneRewind` + `MilestoneSurvival` (`4 x 512 = 2,048` across `[1..9, 10..25, 26..55, 56..99]`, `MIN_MILESTONE_REWIND_ROUND = 5`, `3..=15`R pre-bust rewinds),
  3. `ExploreRandom` (`512` validated legal random-play states across rounds `5..=80`).
- **Data-Driven 9-Tree CRN Counterfactual Twins ("What-If")**: `GameData.soul_tech_trees` derives all 9 soul chains from `data/souls.json` (excluding only `key_item` unlocks and enforcing `Lose` loss budgets); `SnapshotBank` pairs `(base, twin)` under Common Random Numbers (`ResetPlan::TwinPair` / `sample_bank_states`).
- **Tuned `V9` PPO Reset Schedule**: `12%` Crisis / `10%` Milestone / `3%` Explore / `5%` TwinPair (`2` CRN episodes) / `20%` Cliff `Prefix(p75_fail)` / `50%` Fresh (`66.7%` Fresh once `cliff_target` clears).

### Stage 1: From-Scratch `TEACHER_512` Inner/Outer PPO (`120M` steps, `30m 58s` at `65,141 s/s`)
```sh
scripts/torch-cargo run --release --bin pukey-ai -- build-cliff-bench \
  --out checkpoints/v9/benchmarks/v9_cliff_bench.jsonl --count 512 --seed 9200001 \
  --model checkpoints/warmup_2m/best.ot

scripts/torch-cargo run --release --bin pukey-ai -- train \
  --steps 120000000 --envs 256 --rollout-steps 256 --minibatch-size 2048 --device cuda \
  --arch teacher --snapshot-mode v9 \
  --cliff-bench checkpoints/v9/benchmarks/v9_cliff_bench.jsonl \
  --lr 3e-4 --ent-start 0.03 --ent-end 0.01 \
  --eval-every 50 --eval-episodes 256 --seed 42 \
  --out-dir checkpoints/v9/teacher_ppo
```
*Observed Stage 1 result (`upd=1800`, `256` eps)*: **`82.81%` Clear / `46.88%` Zero-Death / `mean_lp = 2.090` / `12.11 t/R`**, `ev = 82.92`, Track-B Cliff **`77.54%` (`79.5%` @ `upd=1832`)**, peak VRAM `4,670 MiB`, mean GPU util `80.7%`.

### Stages 2–4: `TEACHER_512` AlphaZero PVI (`3 x 16 = 48` iters, `1h 53m` total)
Each PVI iteration collects clean + Uniform Exploring Start episodes plus `--snapshot-mode v9` bank/CRN rollouts (`policy_episodes / 4`), refits Critic first on round-balanced MC targets (`CRITIC_REFIT_EPOCHS = 2`, batch `4096`, `BF16` CUDA Graph), searches `anchor_episodes` + cliff + harvested combat/`Win-Shop` states with `80` workers over `GpuEvalServer`, and updates Actor with 3-pool round-uniform minibatches:

```sh
# PVI Stage 1 (16 iters, 29m 58s -> 85.16% clr / 56.64% nd on 512 eps)
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/v9/teacher_ppo/best.ot --snapshot-mode v9 \
  --snapshot-bank checkpoints/v9/teacher_ppo/snapshot_bank.jsonl \
  --cliff-bench checkpoints/v9/benchmarks/v9_cliff_bench.jsonl \
  --iters 16 --policy-episodes 2000 --anchor-episodes 80 --eval-episodes 512 \
  --epochs 4 --batch-size 2048 --lr 8e-5 --device cuda --seed 401 \
  --out-dir checkpoints/v9/teacher_pvi1

# PVI Stage 2 (16 iters, 38m 54s -> 89.65% clr / 59.38% nd on 1,024 eps)
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/v9/teacher_pvi1/best.ot --snapshot-mode v9 \
  --snapshot-bank checkpoints/v9/teacher_pvi1/snapshot_bank.jsonl \
  --cliff-bench checkpoints/v9/benchmarks/v9_cliff_bench.jsonl \
  --iters 16 --policy-episodes 2400 --anchor-episodes 96 --eval-episodes 1024 \
  --epochs 4 --batch-size 2048 --lr 4e-5 --device cuda --seed 501 \
  --out-dir checkpoints/v9/teacher_pvi2

# PVI Stage 3 (16 iters, 44m 44s -> 90.23% clr / 61.91% nd on 1,024 eps)
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/v9/teacher_pvi2/best.ot --snapshot-mode v9 \
  --snapshot-bank checkpoints/v9/teacher_pvi2/snapshot_bank.jsonl \
  --cliff-bench checkpoints/v9/benchmarks/v9_cliff_bench.jsonl \
  --iters 16 --policy-episodes 2400 --anchor-episodes 128 --eval-episodes 1024 \
  --epochs 4 --batch-size 2048 --lr 3.5e-5 --device cuda --seed 601 \
  --out-dir checkpoints/v9/teacher_pvi3
```

### Stage 5: Stationary `TEACHER_512 -> STUDENT_256` Distillation & `.pukey` Export (`3m 34s`)
Distills the frozen `TEACHER_512` champion (`best.ot`) and accumulated `SnapshotBank` via multi-round stationary DAgger (`Actor` FP32 KL/cross-entropy with `30%` shop stratification, `Critic` BF16 HL-Gauss KL + BCE heads with cosine LR decay `0.05..1.0x`), then exports and round-trip verifies `pukey_v9.pukey` (`6,163,888` bytes, `max_diff = 0.000e0`):

```sh
scripts/torch-cargo run --release --bin pukey-ai -- distill-student \
  --teacher checkpoints/v9/teacher_pvi3/best.ot --student-arch student \
  --rounds 8 --episodes 512 --epochs 6 --batch-size 2048 --lr 1e-3 \
  --eval-episodes 1024 --device cuda --seed 700000 \
  --snapshot-bank checkpoints/v9/teacher_pvi3/snapshot_bank.jsonl \
  --cliff-bench checkpoints/v9/benchmarks/v9_cliff_bench.jsonl \
  --export-pukey checkpoints/v9/student_v9/pukey_v9.pukey \
  --out-dir checkpoints/v9/student_v9
```

---

## 6. Benchmark Progression & Controlled A/B Results

### Controlled `35M`-Step `TEACHER_512` A/B Test on RTX 4090 (`--seed 42`, eval on `512` Track-A @ `seed=20000` + `512` Track-B)

| Arm | Track A Clear | Track A Zero-Death | Track A Mean Round | Track B Rescue Clear | Track B Clean Rescue | Throughput / Wall | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `arm_baseline` (`SnapshotMode::Baseline`) | 72.07% | 26.95% | 73.34 | 75.59% | 32.42% | `54,679 s/s` (`11m 02s`) | Legacy `Crisis + Prefix` resets |
| `arm_v9` initial (no `Prefix`, `10%` Twins) | 71.09% | 16.99% | 72.48 | 72.66% | 27.15% | `55,551 s/s` (`10m 50s`) | Rewinds polluted `R1-4`, `50%` Fresh |
| **`arm_v9_tuned` (`f2e0133`, shipped `V9`)** | **78.13%** (**+6.06%**) | **27.15%** (**+0.20%**) | **78.77** (**+5.43**) | **77.34%** (**+1.75%**) | **32.81%** (**+0.39%**) | **`64,505 s/s` (+18%, `9m 19s`)** | `MIN_MILESTONE_REWIND_ROUND = 5` + `20% Prefix` |

### Architecture & Stage Evolution (Validation Seeds)

| Checkpoint / Iteration | Policy Clear (eps) | Policy ND | Policy `t/R` | Search / Track-B Rescue Clear | Notes |
|---|---:|---:|---:|---|---|
| `v6.5` (Myopic `V_run`, pre-`CF-Shop`) | 83.59% (512) | — | — | Search 87.50% (32) | Stalled by myopic shop values |
| `v7_cf_shop` (+510L `CF-Shop` heuristic) | 85.55% (512) | — | — | Search 90.63% (32) | Heavy shop heuristics |
| `v8_long_pvi3` (`256`, `gamma=0.995`) | **95.02%** (2,048) | **72.71%** | 13.73 | Search **96.88%** (64, `78.13%` ND) | `seed=9200000`; `R1-8 C br=0.0322` |
| `v9` `teacher_ppo` (`512`, `120M`) | 82.81% (256) | 46.88% | 12.11 | Track-B 77.54% (`43.36%` clean) | `65,141 s/s` on 4090 (`30m 58s`) |
| `v9` `teacher_pvi1` (`512`, `iter=9`) | 85.16% (512) | 56.64% | 12.14 | Track-B 71.29% (`95.0%` srch @ i9) | `pol_eps=2000, anc=80` |
| `v9` `teacher_pvi2` (`512`, `iter=15`) | 89.65% (1,024) | 59.38% | 12.29 | Track-B 74.02% (`97.9%` srch @ i15) | `pol_eps=2400, anc=96` |
| `v9` `teacher_pvi3` (`512`, `iter=14`) | **90.23%** (1,024) | 61.91% | 12.10 | Track-B 72.07% (`97.7%` srch @ i15) | `pol_eps=2400, anc=128` |
| **`v9` `student_v9` (`256`, `round=3`)** | **90.72%** (1,024) | **66.31%** | **11.96** | **Track-B 81.45% (`52.93%` clean)** | `pukey_v9.pukey` `6,163,888`B, `max_diff=0` |

### Unseen Held-Out Benchmark Comparison (`--seed 20000`, `2,000` Policy eps + `64` Search eps + `512` Cliff Bench)

| Generation / Model | Policy Clear (`2,000` eps) | Policy ND | Mean Round | `R27->99` Survival | `t/R` | Track-B Rescue (`512`) | Search Clear (`64` eps) | Search ND | Search LP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v4` (`256`, Shaped + Heuristics) | 85.10% | 65.15% | 85.72 | 99.65% (`1702/1708`) | — | — | 87.50% (40) | 77.50% | 2.525 |
| **`v8` Champion** (`256`, `gamma=0.995`) | **94.10%** (`1882/2000`) | **73.00%** | **93.78** | **99.84%** (`1882/1885`) | 13.73 | — | **98.44%** (`63/64`) | 75.00% | 2.672 |
| `v9` `TEACHER_512` (`teacher_pvi3`) | 90.05% (`1801/2000`) | 59.90% | 89.92 | 99.72% (`1801/1806`) | 12.17 | 74.22% (`43.36%` cln) | 95.31% (`61/64`) | 68.75% | 2.547 |
| **`v9` Distilled `STUDENT_256`** (`pukey_v9.pukey`) | 89.95% (`1799/2000`) | 68.60% | 89.72 | 99.83% (`1799/1802`) | **11.95** | **85.35% (`57.42%` cln)** | **96.88%** (`62/64`) | **79.69%** | **2.734** |

---

## 7. Key Ablations & Empirical Lessons Learned

1. **Inner/Outer Physical Separation + Uniform Rewards (`v7_cf_shop` -> `v8`)**:
   - Pre-v8 agents used `GAMMA_INTRA = 0.994..0.9998`, `GAMMA_ROUND = 0.995`, and arbitrary `+2/+4/-4/+40/-35` rewards. That compressed Critic credit horizons to ~3–20 rounds, breaking permanent Soul Shop investment decisions and forcing ~510 lines of counterfactual rollout heuristics (`CF-Shop`, `R<=17` cutoffs, and `p != 5` PPO exemptions).
   - Splitting into pure undiscounted outer heads (`v_rounds ∈ [0, 99]`, `p_clear`, `p_nd`) + resetting 1-round tactical head (`v_round`) + **Uniform Exploring Starts** collapsed `SoulShop` disagreement with zero shop heuristics.
2. **Round-Uniform Sampling in Both Critic MC and Actor Distillation (`v8` -> `v8.3`)**:
   - Because `R19–R99` generates ~97% of game steps while ~98% of Game-Over deaths occur in `R1–R18` (especially milestone `R9*`), uniform-over-steps sampling starved `R1–R8` (`C Brier = 0.1849`) and bottlenecked `Win R1-17` Shop distillation; stratifying both Critic MC and Actor minibatches eliminated that starvation.
3. **Legal `SnapshotBank` + 9-Tree CRN Twins + Cliff-Prefix Floor (`v9` `f2e0133`)**:
   - Removing early-death `Prefix` entirely while keeping fixed `50%` non-Fresh resets in initial `v9` hurt clean early-round mastery (`zero_death = 16.99%` vs `26.95%` at `35M`). Restoring `20%` `Prefix(p75_fail)` alongside `MIN_MILESTONE_REWIND_ROUND = 5` and `5%` CRN `TwinPair` yielded **`+6.06%` Track-A clear** (`78.13%` vs `72.07%`) and **`+1.75%` Track-B rescue clear** in the matched `35M` A/B.
4. **`TEACHER_512 -> STUDENT_256` Stationary Distillation Generalization Gap (`+11.13%` Rescue, `+8.70%` ND)**:
   - Distilling the final `TEACHER_512` checkpoint (`teacher_pvi3/best.ot`) into the compact `STUDENT_256` over 8 stationary DAgger rounds (`300k`-state Teacher+SnapshotBank replay) acted as a strong regularizer on `--seed 20000`: Policy clear matched within `0.10%` (`89.95%` vs `90.05%`), while Policy Zero-Death jumped **`+8.70%`** (`59.90% -> 68.60%`, **zero deaths across `R27–80`**), Track-B Cliff Rescue jumped **`+11.13%`** (`74.22% -> 85.35%`, Clean Rescue **`+14.06%`** `43.36% -> 57.42%`), and Search hit **`96.88%` (`62/64`)** with a record **`79.69%` Zero-Death** and **`2.734` LP remaining** (surpassing `v8` Search's `75.00%` ND / `2.672` LP) at `20.5%` lower inference latency.
5. **Turn-Speed Discount Trade-off (`ROUND_TURN_GAMMA = 0.99` vs `0.995`)**:
   - Lowering `ROUND_TURN_GAMMA` from `0.995` (`v8`) to `0.99` (`v9`) produced faster round clears (`11.95 t/R` vs `13.73 t/R`, `R81–99` lethal turns averaging `67.5` damage vs `43.1`), while trading ~4% raw Policy clear rate against `v8` (`89.95%` vs `94.10%`) primarily on early low-LP rounds (`198/201` Student failures in `R1–26`, `R1-8 C br=0.0693` vs `v8`'s `0.0322`). Under Expectimax Search (`64` eps), `v9` Student achieves `96.88%` clear and higher clean survival (`79.69%` vs `75.00%`).
