# Training Recipe & Engineering Notes (`v8` Inner/Outer Architecture)

This document records the complete, reproducible architecture, search formulation, CUDA/BLAS acceleration stack, multi-stage training pipeline, and empirical ablations for training the **PUKEY GODDESS SHOT TRICK** 99-Round Challenge Mode AI (`pukey-ai`).

All evaluation metrics below are measured under the full binary-verified Challenge Mode rules (`DA_GameLevel_05`, Lv.1 -> Lv.20 XP progression, Soul Shop purchases & trick upgrades, tip-based round skipping disabled) on held-out seeds (`--seed 9200000` and `--seed 20000`). See [docs/game-rules.md](game-rules.md) for the exact UE5.8 binary specification.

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
  - Intra-round turn-speed discounting uses **`ROUND_TURN_GAMMA = 0.995`** per turn strictly within the current round (resetting on every round boundary or bust).
  - Every heuristic shaped reward (`+2/+4/-4/+40/-35`, `GAMMA_INTRA`, `GAMMA_ROUND`) was deleted in the `v8` hard cutover.

---

## 2. Network Architecture & Inner/Outer 4-Head Critic (`crates/pukey-ai/src/model.rs`)

### Decoupled Actor & Critic Backbones
Actor (`actor_vs`) and Critic (`critic_vs`) share **zero parameters** and use independent grouped `FlatAdamW` optimizers (`eps = 1e-5`, `wd = 1e-4` on 2D weights only, `0.0` on biases and LayerNorm). Decoupling eliminates long-run value-gradient interference (plasticity collapse), enables 2-stream Actor||Critic CUDA Graph concurrency during PPO updates, and allows on-policy Critic refitting inside PVI without perturbing the Actor.

### 7-Token Entity-Attention + Shared+Soft Residual MoE Trunk
- **7-Token Masked Entity Self-Attention**:
  - Encodes `1` global token + `3` glass slot tokens + `3` Soul Shop offer tokens into `ENTITY_DIM = 64` tokens with masked `ATTN_HEADS = 4` (`HEAD_DIM = 16`, `TOKEN_FFN_DIM = 128`) pre-norm attention and masked mean/max pooling into `TRUNK_IN_DIM = GLOBAL_DIM (182) + 5 × 64 = 502`.
- **Shared+Soft Residual MoE Trunk (`MoeResBlock`, 2 blocks)**:
  - Always-on `HIDDEN_DIM = 256` shared path concatenated with `MOE_EXPERTS = 4` x `64`-dim continuous L2-normalized softmax specialists (`MOE_TOTAL_DIM = 512`) inside a single fused `fc1`/`fc2` projection.
- **Actor Policy Head**: Factorized hierarchical masked log-softmax over phase action families, pairing global trunk logits with entity-specific slot/offer cross-scoring (`ENTITY_HEAD_HIDDEN = 64`). Two-stage greedy decoding (`select_greedy_action`) picks the highest-probability action family, then the best slot/offer within it.
- **4-Head Inner/Outer Critic (`CRITIC_HEAD_HIDDEN = 128`)**:
  1. **`v_rounds`**: 65-bin **HL-Gauss** distributional expectation (`VALUE_MIN = 0.0`, `VALUE_MAX = 99.0`, `BIN_WIDTH = 1.546875`, `HL_GAUSS_SIGMA = 0.75 * BIN_WIDTH`) over undiscounted (`gamma = 1.0`) remaining rounds cleared.
  2. **`v_round`**: Binary-cross-entropy logit predicting 1-round win x turn-speed (`0.995^(win_turn - eff_turn)` on round clear, `0.0` on bust/loss). Isolates low-variance tactical combat & speed from multi-round survival noise.
  3. **`p_clear`**: Full-run probability `P(clear Round 99)` from the current state.
  4. **`p_nd`**: Non-saturated long-horizon probability `P(clear Round 99 with zero FURTHER busts from the current state)`. Remains informative across `R19..R99` even when `p_clear` approaches `100%`.

---

## 3. Inference & CUDA/BLAS Acceleration Stack (`pukey-blas`, `pukey-cuda`, `gpu_eval.rs`)

- **Linux RTX 4090 CUDA Acceleration (`crates/pukey-cuda`, `gpu_eval.rs`, `optim.rs`)**:
  - **Fused `nvcc` Kernels** (`kernels.cu`): `build_tokens`, 7-token attention (`attn7`), masked entity pool+cat, MoE gate+SiLU (`moe_gate_silu`), masked residual LayerNorm (`residual_mask`), hierarchical actor masked `log_softmax` (`actor_heads_lsm`), and vectorized `float4` `critic_pack_kernel`.
  - **Zero-Sync Training Graphs**: `FlatAdamW` packs tensor updates with GPU tensor-scalar schedules (eliminating host-sync `clip_grad_norm` overhead). PPO overlaps the `B = 2048` FP32 Actor graph on the default stream concurrently with the `B = 4096` BF16 Critic graph on a side `CudaStream`, overlapping CPU evaluation on a bounded Rayon pool (`~95k steps/s` PPO rollouts+updates on RTX 4090).
  - **2-Deep Idle-Dispatch `GpuEvalServer`**: Bucketed CUDA Graphs (`[16, 64, 128, 256, 512, 1024, 2048]`) + fused `WithFull(256)` Actor||Critic graph for synchronous PPO rollout + double-buffered pinned host staging for 80 concurrent CPU search workers during PVI.
- **CPU / macOS Parity (`crates/pukey-ai/src/cpu_infer.rs`, `crates/pukey-blas`)**:
  - Isolated CBLAS `sgemm_nt` bridge (`Accelerate.framework` on macOS, `libopenblas` on Linux) + vectorized `fast_exp_f32` + lock-free scratch `CpuNet`, bit-verified against LibTorch and CUDA Graph outputs across all phases.

---

## 4. Belief Expectimax Search (`crates/pukey-ai/src/search.rs`)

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

## 5. Reproducible `v8` Champion Pipeline (`1x RTX 4090`, ~2.5h Training Total)

### Prerequisites
```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
scripts/torch-cargo build --release --locked --workspace
```

### Stage 1: From-Scratch Inner/Outer PPO (`120M` steps, ~24 min at `~95k s/s`)
Trains a strong foundation policy over all 6 phases (including `SoulShop`, with no phase exclusions) using separated Inner (`0.97` lambda, `ROUND_TURN_GAMMA` turn discount) + Outer (`0.98` intra-round / `0.95` cross-round GAE lambda, `gamma = 1.0`) per-phase normalized advantages (`a_vr + 0.35 * a_rnd + 0.50 * a_clr + 0.25 * a_nd`), mixed TD + **round-uniform stratified full-run MC** Critic targets, Crisis Replay (`25%`), and Game-Over cliff prefixes (`30%`).

```sh
scripts/torch-cargo run --release --bin pukey-ai -- train \
  --steps 120000000 --envs 256 --rollout-steps 256 --device cuda \
  --lr 3e-4 --ent-start 0.03 --ent-end 0.01 \
  --eval-every 50 --eval-episodes 256 --seed 42 \
  --out-dir checkpoints/v8_long_ppo
```
*Observed Stage 1 result*: `1,024`-ep baseline at PVI start (`seed=401`): **`84.3%` Clear / `56.1%` Zero-Death / `mean_lp = 2.202` / `13.41 t/R`**, `ev_r = 84.70`.

### Stages 2–4: Large-Batch `v8` AlphaZero PVI (`3 x 16 = 48` iters, ~2h08m total)
Each PVI iteration executes **Policy Evaluation before Policy Improvement**:
1. Collect greedy `policy_episodes` (20% **Uniform Exploring Starts**, injecting one random non-greedy legal action at a random round and recording clean post-perturbation MC suffixes) + bust combat tails (`ROUND_CRISIS_TAIL = 128`) + preceding `Win-Shop` states.
2. **Refit Critic (`critic_vs`) first** on round-balanced MC datasets (`base_cap = p25(N_r)` + 25% empirical bust-round boost, `MAX_ROUND_REPEAT = 12`, `CRITIC_REFIT_EPOCHS = 2`, batch `4096`, `BF16` CUDA Graph) across all 4 heads (`v_rounds`, `v_round`, `p_clear`, `p_nd`).
3. Run Belief Expectimax Search (`80` concurrent workers over `GpuEvalServer`) on `anchor_episodes`, failure-focused cliff episodes (`CLIFF_ROUND_BUDGET = 320`), and harvested crisis combat/`Win-Shop` states (`ANCHOR_CONF_GATE = 0.99` outside local cliff/`LP=0`/risk/strategic states).
4. **Update Actor (`actor_vs`)** using **3-pool round-uniform stratified minibatches** (`45%` DAgger combat / `45%` round-uniform Anchor combat / `10%` round-uniform DAgger+Anchor `SoulShop`, `p75` round cap) with decayed pool weights (`DAGGER_POOL_DECAY = 0.70`, `MAX_DAGGER_POOL = 120_000`).

```sh
# Stage 2 (16 iters, ~38 min)
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/v8_long_ppo/best.ot \
  --iters 16 --policy-episodes 3000 --anchor-episodes 96 --eval-episodes 1024 \
  --lr 8e-5 --device cuda --seed 401 --out-dir checkpoints/v8_long_pvi

# Stage 3 (16 iters, ~45 min -> Policy jumps 86.6% -> 92.2% on 2,048 eps)
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/v8_long_pvi/best.ot \
  --iters 16 --policy-episodes 2800 --anchor-episodes 128 --eval-episodes 1024 \
  --lr 5e-5 --device cuda --seed 501 --out-dir checkpoints/v8_long_pvi2

# Stage 4 Polish (16 iters, ~45 min -> v8 Champion)
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/v8_long_pvi2/best.ot \
  --iters 16 --policy-episodes 2800 --anchor-episodes 128 --eval-episodes 1024 \
  --lr 2.5e-5 --device cuda --seed 601 --out-dir checkpoints/v8_long_pvi3
```

---

## 6. Benchmark Progression

### Architecture Evolution (Held-Out `--seed 9200000` on RTX 4090)

| Checkpoint / Iteration | Policy Clear (eps) | Policy ND | Policy `t/R` | Search Clear (eps) | Search ND | Critic `ALL` Calibration / Notes |
|---|---:|---:|---:|---:|---:|---|
| `v6.5` (Myopic `V_run`, pre-`CF-Shop`) | 83.59% (512) | — | — | 87.50% (32) | 18.75% | Stalled by myopic shop values |
| `v7_cf_shop` (+510L `CF-Shop` heuristic) | 85.55% (512) | — | — | 90.63% (32) | 40.63% | Effective workaround, heavy shop heuristics |
| `v8` Initial (`30M`->`6-iter`, step MC) | 83.79% (512) | 56.84% | 24.12 | 78.13% (32) | 62.50% | Pure 4-head critic; `R1-8 C br=0.1849` starved |
| `v8.3` (`+`Round-Uniform MC/Actor, clean) | 87.89% (512) | 56.84% | 22.35 | 90.63% (32) | 65.63% | `R1-8 C br=0.1435`, `ND br=0.0753`, 0 heuristics |
| `v8_long` Stage 2 (`120M`->`16-iter` PVI1) | 86.57% (2,048) | 60.40% | 13.48 | 95.31% (64) | 70.31% | `120M` PPO discovers 13.5 t/R speed combos |
| `v8_long_pvi2` Stage 3 (`+16-iter`, `anc=128`) | 92.19% (2,048) | 65.33% | 13.73 | 95.31% (64) | 70.31% | `R1-8 C br=0.0754`, `LP=0 SS dis=11.8%` |
| **`v8_long_pvi3` Champion (`+16-iter`)** | **95.02% (2,048)** | **72.71%** | **13.73** | **96.88% (64)** | **78.13%** | **`R1-8 C br=0.0322`, `ALL ev=+0.983`, `dis=0.9%`** |

### Unseen Benchmark Comparison (`--seed 20000`)

| Generation | Policy Clear (2,000 eps) | Policy ND | Policy Mean Round | Policy `R27->99` | Search Clear (eps) | Search ND | Search Mean LP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v4` (Shaped Rewards + Heuristic PVI) | 85.10% | 65.15% | 85.72 | 99.65% (`1702/1708`) | 87.50% (40) | 77.50% | 2.525 |
| **`v8` Champion (`v8_long_pvi3`)** | **94.10%** (`1882/2000`) | **73.00%** (`1460/2000`) | **93.78** | **99.84%** (`1882/1885`) | **98.44%** (`63/64`) | **75.00%** | **2.672** |

---

## 7. Key Ablations & Architectural Lessons Learned

1. **Inner/Outer Physical Separation + Uniform Rewards (`v7_cf_shop` -> `v8`)**:
   - Pre-v8 agents used `GAMMA_INTRA = 0.994..0.9998`, `GAMMA_ROUND = 0.995`, and arbitrary `+2/+4/-4/+40/-35` rewards. That compressed Critic credit horizons to ~3–20 rounds, breaking permanent Soul Shop investment decisions and forcing ~510 lines of counterfactual rollout heuristics (`CF-Shop`, `R<=17` cutoffs, and `p != 5` PPO exemptions).
   - Splitting into pure undiscounted outer heads (`v_rounds ∈ [0, 99]`, `p_clear`, `p_nd`) + resetting 1-round tactical head (`v_round`) + **Uniform Exploring Starts** collapsed `SoulShop` disagreement from `21–34%` down to `3.9%` (`LP=0: 6.0%`) with **zero shop heuristics**, pushing Search to `96.88–98.44%` and Policy to `94.10–95.02%`.
2. **Round-Uniform Sampling in Both Critic MC and Actor Distillation (`v8` -> `v8.3`)**:
   - Because `R19–R99` generates ~97% of game steps while ~98% of Game-Over deaths occur in `R1–R18` (especially milestone `R9*`), uniform-over-steps sampling starved `R1–R8` (`C Brier = 0.1849`, `RemR mae = 26.98R`) and bottlenecked `Win R1-17` Shop distillation.
   - Stratifying `mc_ep` by active round in PPO/PVI Critic refit AND pairing it with 3-pool round-uniform Actor distillation (`45%` DAgger combat / `45%` Anchor combat / `10%` DAgger+Anchor SoulShop) cut `R1-8 C Brier` by **5.7x** (`0.1849 -> 0.0322`) and lifted `v8` Policy from `83.79% -> 87.89%` -> **`95.02%`**.
3. **`120M` PPO Horizon + Fast-Kill Burst Discovery (`13.73 t/R`)**:
   - Extending PPO from `30M` to `120M` steps allowed PPO itself to discover multi-`Blessing` + `Bell` + `Heaven or Hell (Hell)` + `Double-Fist` kill combos (`24 t/R` -> `13.48 t/R`), slashing per-round bust exposure by ~40% while still retaining `Doping -> Demon's Liver` discard coin generation (`~882–934` coins/run).
   - On `--seed 20000` (2,000 policy runs), lethal turns in `R81–99` average **`43.1` damage** using `3.32` tricks (`36.9%` multi-`Blessing`, `126` max 1-turn damage, `125x` max glass multiplier), holding `R81–99` survival to `99.89%` (`1,882/1,884`) and `R27–53` to **`100.0%` (`0` deaths)**.
4. **Large-Batch On-Policy PVI Scale-Up (`2,800–3,000` Policy Eps, `128` Anchor Eps)**:
   - At `1,000` policy eps/iter (~120–150 early failures/iter), Critic calibration in `R1–R9*` oscillated across iterations. Scaling on-policy rollouts to `2,800–3,000` eps (`~6.6M` MC rows/iter) and search anchors to `128` eps stabilized `R1–R8` / `R9*` calibration monotonically through 48 PVI iterations down to **`0.9%` Policy-vs-Search disagreement (`kl = 0.000`)**.
