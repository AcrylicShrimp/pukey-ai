# Training Recipe & Engineering Notes

This document records the complete, reproducible architecture, search formulation, training pipeline, empirical ablations, and lessons learned for training the **PUKEY GODDESS SHOT TRICK** 99-Round Challenge Mode AI (`pukey-ai`).

All metrics below are evaluated on **unseen fixed seeds (`--seed 20000`)** under the full binary-verified Challenge Mode rules (`DA_GameLevel_05`, Lv.1 -> Lv.20 XP progression, Soul Shop purchases & trick upgrades, tip-based round skipping disabled). See [docs/game-rules.md](game-rules.md) for the exact UE5.8 binary specification.

---

## 1. Environment & Reward Formulation (`pukey-sim`)

- **Simulator**: Pure-Rust, zero-`unsafe`, binary-verified implementation (`crates/pukey-sim/src/state.rs`) loaded strictly from `data/*.json` tables.
- **Exact Belief Tracker** (`crates/pukey-sim/src/belief.rs`): Analytical, particle-free distribution over consistent hidden drink worlds (`consistent_worlds`), updated on `Check`, `Heaven or Hell`, and `Cheer` observations with zero information leakage (deferred `Double-Fist` and `Bell of Confusion` RNG rolls at `Cheer` resolution).
- **Observation (`OBS_DIM = 398`)** (`crates/pukey-sim/src/obs.rs`):
  - `GLOBAL_DIM = 182`: player/Fam alcohol & max-alcohol ratios, persistent `Cool Off` max-alcohol penalty (`obs[26]`), round/milestone/LP/XP/level/coins/hand counts/trick ranks/unlocked drinks/active Fam rules/pending turn effects.
  - `3 × SLOT_DIM (24) = 72`: per-glass intact/opened/first-pick flags, exact analytical drink belief distribution, expected alcohol deltas, exact bust/kill/draw probabilities.
  - `3 × OFFER_DIM (48) = 144`: per-SoulShop offer presence, cost, affordability, soul category, unlocked drink/trick target embeddings.
- **Action Space (`NUM_ACTIONS = 48`)** (`crates/pukey-sim/src/action.rs`):
  - Board reroll (`AcceptBoard`, `RerollBoard`), trick phase (`EndTrickPhase`, untargeted & slot-targeted active tricks including `Heaven or Hell` Water/Hell choice), glass selection (`0..3`), card-type excess discard, Fam rule suggest (`AcceptFamRule`, `ChangeFamRule`), Soul Shop (`BuySoulOffer(0..3)`, `LeaveSoulShop`).
- **Reward & Discount Schedule**:
  - `GAMMA_INTRA = 0.9998` (within a round), `GAMMA_ROUND = 0.995` (across round clears).
  - Round clear: `+1.0` (`+2.5` on milestone rounds `9, 18, 27, 36, 45, 54, 63, 72, 81, 90`).
  - Final Round-99 clear: `+40.0` (Zero-Death, `total_busts == 0`) or `+25.0` (with prior busts).
  - First bust (or unforced death via `Cool Off` overuse / 80-turn timeout): `-25.0`; subsequent busts: `-1.0`.
  - `transition_reward_gamma` matches `step()` bit-for-bit across all terminal, continuing non-fatal bust (`gamma = GAMMA_INTRA`), and Win/Lose `SoulShop` transitions.

---

## 2. Network Architecture (`crates/pukey-ai/src/model.rs`)

### Decoupled Actor & Critic Backbones
Actor (`actor_vs`) and Critic (`critic_vs`) share **zero parameters** and use independent `AdamW` optimizers (`eps = 1e-5`, `wd = 1e-4` on 2D weights only, `0.0` on biases and LayerNorm). Decoupling eliminates long-run value-gradient interference (plasticity collapse), doubles CPU inference throughput during single-role calls (`infer_batch_actor` vs `infer_batch_critic`), and allows on-policy Critic refitting inside PVI without perturbing the Actor.

### Encoder & Heads
- **Entity Self-Attention Encoder**:
  - Projects glass slots (`3 × 24 -> 3 × 64`) and Soul Shop offers (`3 × 48 -> 3 × 64`) into `ENTITY_DIM = 64` tokens with masked 4-head self-attention (`HEAD_DIM = 16`, `TOKEN_FFN_DIM = 128`) and masked pooling into `TRUNK_IN_DIM = 182 + 5 × 64 = 502`.
- **Residual Trunk**: `HIDDEN_DIM = 256` LayerNorm residual MLP with orthogonal initialization.
- **Actor Policy Head**: Factorized hierarchical masked log-softmax over phase action families, pairing global trunk logits with entity-specific slot/offer cross-scoring (`ENTITY_HEAD_HIDDEN = 64`). Two-stage greedy decoding (`select_greedy_action`) picks the highest-probability action family, then the best slot/offer within it.
- **Critic Value & Survival Heads** (`CRITIC_HEAD_HIDDEN = 128`):
  - **HL-Gauss Distributional Value Head**: `NUM_VALUE_BINS = 65` bins spanning `[VALUE_MIN = -60.0, VALUE_MAX = 124.0]` (`BIN_WIDTH = 2.875`, `HL_GAUSS_SIGMA = 0.75 * BIN_WIDTH`), trained with cross-entropy against Gaussian-smoothed return targets.
  - **Zero-Death Probability Head (`P_nodeath`)**: Predicts `P(clear Round 99 with zero FURTHER busts from current state)`, trained via binary cross-entropy on exact Monte Carlo outcomes.
- **Pure-Rust CPU Inference (`crates/pukey-ai/src/cpu_infer.rs`)**: Lock-free micro-tiled `CpuNet` mirrored directly from LibTorch weights (parity-tested against `tch`), used for Rayon-parallelized rollouts and batched Expectimax leaf evaluation.

---

## 3. Belief Expectimax Search (`crates/pukey-ai/src/search.rs`)

Search performs exact belief-weighted Expectimax across every decision phase:
- **`SelectGlass`**: Exact world enumeration + deferred `Double-Fist`/`Bell` proc branching.
- **`TrickPhase`**: 4-ply iterative batched frontier expansion (`MAX_TRICK_ROOT_EXTRA_PLIES = 3`, `MAX_TRICK_FRONTIER_PER_PLY = 48`), round-robin balanced across root actions, ensuring every offensive/combo trick family in hand is explored via its top-prior slot plus defensive escapes whenever `board_bust_risk > 0`.
- **`BoardReroll`**: 2-step multi-reroll dynamic programming over 4-pattern stratified boards + 2-ply trick lookahead (`allow_fast_exit` eval-only shortcut disabled during distillation).
- **`FamRuleSuggest`**: Exact `Hangover` hand-slot enumeration + CRN-deduplicated `Prohibition`/`Chaos Trick` sampling + analytical top-6 `ChangeFamRule` proposals with 2-ply trick lookahead.
- **`DiscardExcess`**:
  - **Exact Mandatory-Discard Dominance Theorem**: Since excess discards are commutative and no final hand can retain more than `hand_limit` copies of any card type, any card type with `count > hand_limit` is immediately discarded with zero tree expansion (crucial after `Doping` spawns 20–35 `Demon's Liver` cards).
  - Otherwise exact kept-multiset enumeration (`MAX_KEPT_MULTISETS = 64`) with next-turn danger lookahead.
- **`SoulShop`**: Evaluates all valid purchase subsets (`2^3 = 8` masks bounded by `shop_searches_left` and coins) against stratified next-round boards.

### Value Objective & Phase-Aware KL Policy Improvement
Each tree node propagates `(bust, p_nd, q)` with Bellman-exact `BustLeaf` evaluation on continuing non-fatal busts and `p_nd = 1.0` on `Terminal { cleared: true }`:

```text
U(a) = W_ND * p_nd(a) + q(a) - W_BUST * bust(a)
       (W_ND = 25.0, W_BUST = 200.0)

pi*(a) ∝ pi_0(a) * exp(U(a) / tau(phase))
best_act = argmax_a (U(a) / tau(phase) + log pi_0(class(a)))
```

- Symmetry-equivalent glass actions share pooled `logsumexp` class priors and uniform within-class splits, eliminating spurious disagreement flags on identical unopened glasses.
- **Phase-aware temperature**:
  - `KL_TAU_COMBAT = 2.0` (`TrickPhase`, `SelectGlass`): calibrated 4-ply tactical search overrides.
  - `KL_TAU_MACRO = 3.0` (`SoulShop`, `BoardReroll`, `DiscardExcess`, `FamRuleSuggest`): shields multi-round PPO deck building from 1-step Critic estimation noise while still guaranteeing 100% override on preventable busts (`ΔU = 200 * Δbust`).

---

## 4. Reproducible End-to-End Training Recipe

### Prerequisites
```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
scripts/torch-cargo build --release --locked --workspace
```

### Stage 1: From-Scratch PPO (`12M` steps, ~30 min on Apple Silicon MPS)
Trains a strong full-run macro+micro foundation policy with round-aware GAE (`lambda = 0.98` intra-round, `0.95` across rounds), phase-normalized advantages (so ~1% `SoulShop` steps are never drowned out by combat steps), cosine LR decay, Crisis Replay (`25%`), and Dynamic Cliff Prefix rollouts (`30%`, automatically tracking the empirical `p75 + 2` bust round with exact Pardo et al. Critic value bootstrapping on truncation).

```sh
scripts/torch-cargo run --release --bin pukey-ai -- train \
  --steps 12000000 \
  --envs 128 \
  --rollout-steps 256 \
  --lr 0.0003 \
  --ent-start 0.015 \
  --ent-end 0.002 \
  --eval-every 15 \
  --eval-episodes 128 \
  --device mps \
  --out-dir checkpoints/challenge_v2_ppo
```

*Observed Stage 1 result (`--seed 20000`, 500 eps Policy)*: `78.0%` Clear, `49.2%` Zero-Death, `mean_round = 81.49`, `mean_lp = 1.928`.

### Stage 2: AlphaZero Policy+Value Iteration (`v2`, 4 iters, ~26 min on MPS)
Alternates **Policy Evaluation BEFORE Policy Improvement** every iteration:
1. Collect `policy_episodes` greedy episodes in parallel (`CpuNet`), harvesting bust tails (`ROUND_CRISIS_TAIL = 128`) + preceding Win `SoulShop` (`RECENT_SHOP_ROUNDS = 1`) + exact Greedy Monte Carlo returns and Zero-Death targets.
2. **Refit Critic (`critic_vs`) first** using dynamic per-round downsampling (`base_cap = p25(N_r)` across active rounds, `MAX_ROUND_REPEAT = 2`, `CRITIC_REFIT_EPOCHS = 2`) so short early rounds (`R1–R9*`) are never drowned out by 48-turn late rounds or overfitted by repeated oversampling.
3. Rebuild `CpuNet` with the calibrated Critic and label harvested crisis states + full-run Search anchors + fast dynamic cliff Search anchors (stopping at empirical `p75_bust_round`).
4. Update Actor (`actor_vs`) on 50/50 stratified `DAgger` + `Anchor` minibatches with decayed pool weights (`DAGGER_POOL_DECAY = 0.70`, `MAX_DAGGER_POOL = 120_000`).

```sh
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/challenge_v2_ppo/best.ot \
  --iters 4 \
  --policy-episodes 600 \
  --anchor-episodes 10 \
  --lr 0.0002 \
  --seed 500000 \
  --device mps \
  --out-dir checkpoints/challenge_v2
```

*Observed Stage 2 result (`--seed 20000`)*: Policy (2,000 eps) `84.3%` Clear / `62.6%` Zero-Death; Search (40 eps) `82.5%` Clear / `70.0%` Zero-Death; Critic `EV = +0.486`, `Brier = 0.0878`.

### Stage 3: High-Sample Dynamic-Downsampled PVI Polish (`v4` Champion, 4 iters, ~37 min on MPS)
Resumes from Stage 2 on fresh seeds (`1200000`) with `800` policy episodes/iter and lower cosine LR (`1.2e-4`), driving Critic calibration to `EV = +0.673 / Brier = 0.0538` and pushing `R9*` milestone deaths down by **80%** (`5 -> 1` out of 40):

```sh
scripts/torch-cargo run --release --bin pukey-ai -- distill \
  --resume checkpoints/challenge_v2/best.ot \
  --iters 4 \
  --policy-episodes 800 \
  --anchor-episodes 10 \
  --lr 0.00012 \
  --seed 1200000 \
  --device mps \
  --out-dir checkpoints/challenge_v4
```

> **Shortcut**: With the current `distill.rs` (which already includes dynamic per-round downsampling, Policy Evaluation before Search, `RECENT_SHOP_ROUNDS = 1`, and `KL_TAU 2.0 / 3.0`), a single 6–8 iteration `distill` run (`--policy-episodes 800 --anchor-episodes 10`) from Stage 1 PPO reproduces the full `v4` progression directly.

### Evaluation & Diagnostics
```sh
# Policy-only benchmark (2,000 unseen episodes + tactical autopsy)
scripts/torch-cargo run --release --bin pukey-ai -- eval \
  --mode policy --model checkpoints/challenge_v4/best.ot \
  --episodes 2000 --seed 20000 --autopsy

# Belief Expectimax Search benchmark (40 unseen episodes + tactical autopsy)
scripts/torch-cargo run --release --bin pukey-ai -- eval \
  --mode search --model checkpoints/challenge_v4/best.ot \
  --episodes 40 --seed 20000 --autopsy

# Critic calibration diagnostics (per-round EV, Brier, ECE10, BCE)
scripts/torch-cargo run --release --bin pukey-ai -- diagnose \
  --model checkpoints/challenge_v4/best.ot \
  --episodes 200 --search-episodes 0 --seed 20000
```

---

## 5. Benchmark Progression (`--seed 20000`, Unseen)

| Stage / Checkpoint | Policy Clear (eps) | Policy Zero-Death | Policy `R27->99` | Search Clear (40ep) | Search Zero-Death | Search `R9*` Deaths | Critic `EV` / `Brier` (200ep) |
|---|---:|---:|---|---:|---:|---:|---|
| Stage 1 PPO (`v2_ppo`) | 78.0% (500) | 49.2% | 96.3% | — | — | — | `+0.210` / `0.5386` |
| Stage 2 PVI (`v2`) | 84.3% (2,000) | 62.6% | 99.47% | 82.5% (33/40) | 70.0% (28/40) | 5 | `+0.486` / `0.0878` |
| Dynamic PVI (`v3`, 3-round shop) | 78.8% (500) | 60.8% | 99.49% | 85.0% (34/40) | 70.0% (28/40) | 2 | `+0.643` / `0.0706` |
| **Champion PVI (`v4`)** | **85.1% (2,000)** | **65.2%** | **99.65%** | **87.5% (35/40)** | **77.5% (31/40)** | **1** | **`+0.673` / `0.0538`** |

Highlights of the **`v4` Champion** (`checkpoints/challenge_v4/best.ot`):
- **Search (40 unseen eps)**: `87.5%` Clear (`35/40`), `77.5%` Zero-Death (`31/40`), `mean_round = 87.78`, `mean_lp = 2.525` (`2.89 / 3.00` among clears, `88.6%` Zero-Death among clears, zero runs with 2+ busts, **`100.0%` (`35/35`) clear rate past Round 16**).
- **Policy-only (2,000 unseen eps)**: `85.10%` Clear (`1,702/2,000`), `65.15%` Zero-Death, `99.65%` clear rate past Round 26 (`1,702/1,708`, `0` deaths in `R54–80`), `0` timeouts, `0` `Cool Off` self-destructs (`115s` total for 24.9M steps).
- **Critic Calibration (200 unseen eps)**: `ALL EV = +0.673`, `Brier = 0.0538`, `BCE = 0.2587`, `R81–99 Brier = 0.0298`.

---

## 6. Key Ablations & Lessons Learned

Every major design choice above was validated by controlled ablation:

1. **Critic Refit Order in PVI (`Policy Evaluation -> Policy Improvement`)**:
   - After Stage 1 stochastic PPO, the Critic severely underestimated greedy survival (`predP = 0.277 vs empND = 0.796`, `R51–80 EV = -0.188`) because stochastic 11k-step rollouts bust far more often than greedy play. Moving Greedy MC Critic refit *before* Search inside each PVI iteration calibrated the Critic from iteration 0 (`Brier 0.5386 -> 0.1826` in one refit).
2. **KL-Regularized `best_act` vs Unregularized `argmax U`**:
   - Using unregularized `argmax_a (50 * p_nd + q)` for Search action selection caused Search to chase `±0.02` leaf Critic noise in `DiscardExcess` (`83.4%` disagreement) and `SoulShop`, collapsing Search clear rate to **`0%` (`0/16`)**. Aligning `best_act` with the exact KL-regularized optimal policy `argmax_a (U / tau + log pi_0)` instantly lifted Search from **`0% -> 100%` (`10/10`)** on the exact same checkpoint.
3. **Dynamic Downsampling vs Oversampling for Round Imbalance**:
   - Because late rounds take ~48 turns while `R1–R9*` takes ~5 turns, uniform-over-steps sampling gave `R1–R9*` only `1.2%` of Critic updates (`R1–8 EV = +0.029`) despite accounting for `97%+` of deaths.
   - Oversampling `R9*` via `P(r) = 0.5*Uniform + 0.5*BustFreq` over 3 full epochs repeated the same ~15k `R9*` samples **55×**, causing severe memorization (`unseen R9* BCE: 0.58 -> 2.99`, `R81–99 EV: +0.22 -> -0.28`).
   - Switching to **dynamic per-round downsampling** (`base_cap = p25(N_r)`, `MAX_ROUND_REPEAT = 2`) eliminated overfitting completely and boosted Critic `EV` across every regime (`R1–8: +0.029 -> +0.145`, `R81–99: +0.221 -> +0.645`, `ALL: +0.486 -> +0.673`).
4. **Protecting Multi-Round `SoulShop` Builds (`RECENT_SHOP_ROUNDS = 1`, `KL_TAU_MACRO = 3.0`)**:
   - Harvesting 3 prior shop rounds (`RECENT_SHOP_ROUNDS = 3`) flooded `DAgger` with noisy 1-step `SoulShop` targets (`31.5%` disagreement), delaying `Lucifabsinthe` (`Weak +1 / Heaven or Hell`) from `R3.8` to `R15.1` and costing `-5.5%p` Policy clear rate.
   - Similarly, setting `KL_TAU_COMBAT = 1.0` during distillation made `TrickPhase` targets too sharp (`Anchor Tr dis%` jumped `2.4% -> 6.2%`, collapsing `pol_nd 66.5% -> 23.0%`).
   - Combining `KL_TAU_COMBAT = 2.0`, `KL_TAU_MACRO = 3.0`, and `RECENT_SHOP_ROUNDS = 1` achieved the best of all worlds (`v4`: `85.1%` Policy / `87.5%` Search / `77.5%` Zero-Death).

---

## 7. Emergent Strategy Discovery: "Doping + Demon's Liver" Economy

Under the true UE5.8 binary rules (where `Cool Off` permanently reduces `PersistentAlcoholMaxBonus` across the entire run, `GetLastDrink` accumulates drinks across turns in the V2 loop, and `DiscardCurrentSkillItems` refunds `+20` coins for any excess card including passive buffs), the RL agent autonomously abandoned `Cool Off` (`1.17 uses/run`) and discovered an emergent late-game engine:
- Unlocks `Beelzebourbon` early (`avg_R = 6.1`) and maxes `Doping` to `Lv.4 (100%)`.
- Plays `Doping` mid-round to draw `10–30+` `Demon's Liver` cards at `DrawCard`.
- Retains `6–7` `Demon's Liver` cards (`-18` to `-28` intoxication per drink = near-total immunity to even `Hellspirytus +9`) while discarding all excess copies for `+20` coins each (`960+` coins maintained continuously).
- Uses the unlimited coin bank to reroll lethal Fam rules (`Femme's Blessing` `95.4%`, `Demon's Decree` `93.4%`), driving post-R16 Search clear rate to **`100.0%` (`35/35`)**.
