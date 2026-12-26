# PUKEY GODDESS SHOT TRICK — Complete Game Rules & Mechanics Specification

This document specifies the exact runtime rules, state transitions, C++ arithmetic formulas, opponent AI, and balance tables of **PUKEY GODDESS SHOT TRICK**, derived from static and bytecode analysis of `bin/` (`UE 5.8` Win64 Shipping binary and decoded Zen assets). Cross-referenced data tables live under `data/`.

---

## 1. Overview & Game Modes

Players compete against the demon bartender (**Femme Soule**, internally `Fam` / `Bartender`) in a Russian-roulette drinking duel over 3-glass boards generated directly from the deck rules (`SetupDrinkDeck`). Each round ends when either side's `AlcoholCurrent >= AlcoholMax` (**Bust**).

- **Normal Mode**: Progresses across `DA_GameLevel_01` through `DA_GameLevel_04` (3 rounds per level; 12 story/main rounds total). Advancement between levels requires clearing the level's round requirements and key items (`DA_KeyItem_Silver`, `DA_KeyItem_Gold`, `DA_KeyItem_GoddessFragment`, plus win count / script checks on Level 3–4).
- **Hard Mode** (`MainGameRule.HardModifiers`, `BCS_DifficultyModifiers`):
  - `FamAlcoholMaxMultiplier = 1.5` (applied to each round's `FamAlcoholMax` and rounded to nearest integer, min `1`).
  - All other `BCS_DifficultyModifiers` multipliers are currently `1.0` (`SpecialDrinkRateMultiplier`, `DrinkRerollCostMultiplier`, `FamRuleChangeCostMultiplier`, `TrickUseCoinCostMultiplier`, `SoulCostMultiplier`, `XPMultiplier`), with `FamSkillWeightMultipliers = []`.
  - Player level-up thresholds use `XPToThisLevelHard` instead of `XPToThisLevel` (`data/main_game_rule.json`).
- **Challenge Mode** (`DA_GameLevel_05`, unlocked via Ending `10`):
  - `99` configured rounds (`FamAlcoholMax` scaling from `6` to `258`, Hard/Challenge `x1.5` rounded to `9..387`), `ChallengeInitialCoins = 300`, `RerollCostBase = 50` (overridden to `60` from round index `10` onward where `FamAlcoholMax >= 25`), `FamSkillComboBaseChance = 0.0` (uses the selected L1–L4 table's skills and combos).
  - `ChallengeSkipOptions`: spend `400` coins to skip `5` rounds, or `800` coins to skip `10` rounds.
  - Clear condition: `RequiredLevelWinCount = 99`.

### Core Initial Constants (`data/main_game_rule.json`)

- `InitialAlcoholMax`: `14` (base player starting max before level/soul bonuses; `DT_PlayerLevelStatus` Level 1 lists `AlcoholMax = 15`, `HandLimit = 2`, `LP = 0`).
- `MaxAlcoholMax`: `99`.
- `InitialCoins`: `100` (`300` in Challenge); `MaxCoins`: `999`.
- `InitialCurrentSkillItemCount`: `3`.
- `InitialUnlockedDrinks`: `[DA_Drink_0010 (Hellmouth), DA_Drink_0020 (Hellquila)]`.
- `HandDiscardCoinPerCard`: `20` (paid when discarding excess cards above `HandLimit`).

---

## 2. Turn & Round State Machine

Gameplay progresses through GameplayAbilities (`GA_MainGameState_*`) owned by the `MainGameDirector`:

1. **`GA_MainGameState_Start`**
   - Sets Bartender `AlcoholMax = GetCurrentFamAlcoholMax()`, Player `AlcoholCurrent = 0`.
   - Calls `InitDrinkDeckOption(UnlockedDrinks)` and sets `CurrentRoundIndex = ClearedRoundIndex + 1`.
   - Transitions to `GA_MainGameState_PlayDrinkToBoard`. *(An alternate setup branch `CustomDeck -> 1stCheers` exists in `State/`, while `Start` defaults `NextStateAbilityClass` to `PlayDrinkToBoard`.)*
2. **`GA_MainGameState_PlayDrinkToBoard`** (Drink / Reroll Phase)
   - Calls `SetupDrinkDeck()` to generate **3 drinks** directly for the board (`GlassesOnBoard`).
   - Player may either **Lock In** (`Accept`) or pay the **Change / Reroll** coin cost (`RerollCost`) to regenerate the deck and deal 3 new drinks.
   - Transitions to `GA_MainGameState_ShuffleDrinksOnBoard`.
3. **`GA_MainGameState_ShuffleDrinksOnBoard`**
   - Broadcasts `Bacchus.Event.Shuffle.End`, triggers `Bacchus.DrinkEffect.Type.ToDrink` / glass visual effects, and hides glass contents by shuffling positions.
   - Transitions to `GA_MainGameState_SelectTrickCard`.
4. **`GA_MainGameState_SelectTrickCard`** (Drunken Deception Phase)
   - Player may use zero or more usable Trick Cards from hand (subject to `CanUseTrick`: effective required intoxication, coin tax, sealed/locked restrictions, and `bRequiresUnopenedGlass` if applicable).
   - Several trick effects (`Double-Fist`, `Bell of Confusion`, `Breakthrough`, `Pukey Kiss`) set `bForceMoveToSelectGlass = true`, immediately ending the Trick phase and advancing into glass selection.
   - `Double-Fist` and `Bell of Confusion` roll their proc % on trick `Activate` (BP `@0014`, `@003a`, `@0060`) and apply the outcome later; the simulator and search marginalize over those outcomes until `Cheer` with zero info leak.
   - `Resetting Shot` resolves immediately (`Intermediate = true`) and has no other-active-card requirement in `CanUseTrick` (`0x4ded680`). Under `Sudden Death`, `ChangeAllCurrentSkillItemsByRandom` (`0x4e0846c`) filters special drink cards to the active deck alcohol whitelist (`{5, 9}`).
   - Otherwise, selecting "Proceed to Glass" transitions to `GA_MainGameState_SelectGlassPlayer`.
5. **`GA_MainGameState_SelectGlassPlayer`**
   - Unless skipped by `Bacchus.SkillEffect.Drink.Skip.Player` (e.g., `Breakthrough`), the player selects `1` glass (or `2` if `Bacchus.SkillEffect.Drink.Twice.Player` from `Double-Fist` is active).
6. **`GA_MainGameState_SelectGlassBartender`**
   - Fam selects `1` glass uniformly at random from the remaining board glasses (or `2` if `Bacchus.SkillEffect.Drink.Twice.Fam` from `Bell of Confusion` is active).
   - Transitions to **`GA_MainGameState_Cheer`** (if neither side was blocked, via `GA_MainGameState_SelectedGlassBoth` cleanup flow) or runs `Cheer` before returning remaining glasses.
7. **`GA_MainGameState_Cheer`** (Resolution Phase)
   - **Order of resolution**:
     1. **Bartender drinks first**: `Bartender.DrinkerStatus.Drink(...)` resolves Bartender's selected glass(es).
     2. **Player drinks second**: `Player.DrinkerStatus.Drink(...)` **always** runs second — even if Bartender busted first, and even with an empty glass list `[]` on `Breakthrough` (`0x4da9b9e`, broadcasting `PlayerTurnAlc = 0`). `Femme's Blessing` (`0x4dd5718`) checks whether both drink events fired and applies `-10` player max (immediately checking Bust) whenever `PlayerTurnAlc <= FamTurnAlc`.
     3. **Deferred `Last Call` + `Pukey Kiss`**: when `Pukey Kiss` is active alongside `Last Call` (`0x4da9dea`, `0x4daa37f`, `0x4dab980`), Fam's initial drink defers `OverkillOnly` and bust checks until after `Pukey Kiss` redirects `max(0, delta)` onto Fam, then evaluates `InvertAlcohol` -> `OverkillOnly` -> bust once.
     4. **Passive lifetime tick (`0x4dabc10`)**: `BuffDebuff` (`Demon's Liver` / `Bad Buzz`) `remain_turns` decrements during `Drink` post-processing before bust checks, so `BustBoth` draw rematches do not extend 1-turn cards.
   - Returns drank drinks back to `DrinkDeck` via `AddDrinkToDeckRandom(..., false)` and broadcasts `Bacchus.Event.Glass.ReturnToDeck` and `Bacchus.Event.Drank`.
   - **Bust Check**:
     - If both busted: activates `GA_MainGameState_BustBoth` — **Draw Rematch** in the same round (`AlcoholCurrent = 0` for both, no life lost, no shop, keeping modified `Player.AlcoholMax` reductions from `Cool Off` and `Femme's Blessing`), **after** `CS_Battle_Draw` runs `BP_ChobiCommand_AddCoinBattleWin` to award the base victory coin payout `2 * (player_alcohol + fam_alcohol) * round_coin_multiplier * coin_cost_rule_mult` (without the overkill bonus, since `IsFamOverkill` returns false when `Player->Drinker+0x120 != 0`).
     - If Bartender busted only: activates **`GA_MainGameState_BustBartender`** (Victory: awards `CalcVictoryCoinReward()`, calls `MarkFamWon()`, offers Search Mode / continue).
     - If Player busted only: activates **`GA_MainGameState_BustPlayer`** (Defeat: checks `LP`; if `LP == 0`, transitions to `GameOver` -> `ApplyGameOverGrowth` / XP conversion; if `LP > 0`, enters `StartFromLose` Search Mode).
   - If neither busted: transitions to **`GA_MainGameState_SelectedGlassBoth`**, broadcasts `Bacchus.Event.Turn.End`, clears remaining glass from board, and advances to `GA_MainGameState_DrawCard`.
8. **`GA_MainGameState_DrawCard`**
   - Runs `ApplyReplaceHandOnDraw` first (`Pukey Kiss` clears the hand and ALL queued `DrawCardEffects` — including `Doping` — before re-adding `0/1/2/3` `Check`s, `0x4dab66d`). Otherwise draws `1` random trick from each drank bottle's `AdditionalSkills` (`70% Check`, `20% Double-Fist`, `10% Cool Off`) using **pre-draw** hand counts for `HandCountDrawDecay` across `Double-Fist`, **plus** `AdditionalSpecialSkill` (`DA_Drink_0050`–`DA_Drink_0110`), plus queued `DrinkerStatus.DrawCardEffects` (`Doping` Demon's Livers, `Breakthrough` Checks). Enforces `HandLimit` discard / `20`-coin per card refund if over limit.
   - Note: `bEndsFamSkillOnBegin = true`, ending active per-turn Fam rules on entry.
   - In the V2 loop, `DrawCard` transitions to **`GA_MainGameState_SuggestChangeRules`** (`FamRuleGauge >= 3` rule activation & optional coin reroll) -> **`GA_MainGameState_ReduceAlcohol`** (`AddCurrentTurn(1)`) -> **`GA_MainGameState_PlayDrinkToBoard`** (`ChoiseSkillItem` is unused in V2).

---

## 3. Exact C++ Formulas & Edge Cases

### 3.1 `RoundFloorClamp` (`0x144decd20`)

Shared helper used by `CalcDrinkDeckBonus`, `ApplyCoinGainedMultiplier`, `RerollCost`, `FamRuleChangeCost`, and `TrickUseCoinCost`:

- Each float multiplier `m` defaults to `1.0` if `NaN` or `< 0.0`.
- Computes `clamp(floor(base * m1 * m2), 0.0, 2147483647.0)` using floor rounding (`roundpd $0x1`) and integer truncation (`cvttsd2si`).

### 3.2 `BCS_DrinkerStatusComponent::Drink` (`0x144da9a40` wrapper / `0x144da9b50` body)

Given selected `Drinks` and per-glass float `Multipliers`:

1. **Per-glass scaling**:
   - Each drink's effective `Alcohol` (`+0x4c`, after `Double`/`Triple` on `DrinkDeck.Setup` / `Glass.ToBoard` or `Astaquila` bartender-alcohol mirroring) is multiplied by its glass multiplier (`Demon's Blessing`), truncated toward zero (`cvttss2si`), and **clamped to `[-99, +99]`**. Neither `Double`/`Triple` (`0x144dd4250..0x144dd434c`) nor `Drink` (`0x144da9bf2..0x144da9c3a`) skips `bIgnorePerGlassAlcoholEffects` (`Water`), so `Water` (`-3`) scales under `Blessing` and `Double`/`Triple` (e.g., `-3 * 4 = -12`, `-3 * 2 = -6`, `-3 * 2 * 3 = -18`). Mid-turn `Heaven or Hell` glass replacements do not re-broadcast `Bacchus.Event.Glass.ToBoard`, so they bypass `Double`/`Triple` while still receiving `Demon's Blessing`.
   - **`ApplyPerGlassAlcoholEffects` (`0x144da9910..0x144da9a35`)**: called once per glass (`0x144daa046..0x144daa088`) before turn-level `DrinkResultEffects`. When per-glass effects (`Demon's Liver` / `Bad Buzz`) are present:
     - For normal drinks (`bIgnorePerGlassAlcoholEffects == 0`): each effect updates `val = clamp(val, -99, 99) + offset`, then floors the glass result at `0` (`if val < 0 { val = 0; }`, `0x144da99ff`) and clamps to `[-99, 99]`.
     - For `Water` (`bIgnorePerGlassAlcoholEffects != 0`): each effect runs on `cur = clamp(val, -99, 99)` and updates `val = next` **only if `next > cur`** (`0x144da99b3`), with no `0` floor — so `Water` ignores `Demon's Liver` (`-1..-4`) while still taking `Bad Buzz` (`+1`, e.g., `-3 -> -2`).
   - Sum of post-per-glass alcohol = `delta`; sum of `Drink.TP` (`+0x5c`) = `tp_delta`.
   - Sets strong-drink reaction byte (`+0x1a1`) when `delta >= 5` (Blueprint cheer animation checks `>= 4`).
2. **`DrinkResultEffects`** (`+0x1a8`, in order, after the per-glass sum):
   - Runs remaining turn-level effects (`Double-Fist` halve, `slot 87` modifies `delta`, `slot 88` triggers post-side-effects):
     - **`GiveDeltaAlcohol`** (`Pukey Kiss`): `slot 87` records `Value = max(0, delta)` and sets Player's `delta = 0`; `slot 88` directly adds `Value` to Bartender's `DrinkerStatus` via `0x144dabce0 -> 0x144dabdad -> 0x144dab980`.
     - **`InvertAlcohol`** (`Demon's Decree`): if `delta == 0` returns `0`; if `delta > 0` returns `-min(delta, max(0, AlcoholCurrent))`; if `delta < 0` returns `clamp(-delta, -99, 99)`.
     - **`OverkillOnly`** (`Last Call`): if `AlcoholMax <= AlcoholCurrent + delta < AlcoholMax + max(1, OverkillAlcoholMargin)`, returns `max(0, AlcoholMax - ResetBelowMax) - AlcoholCurrent` (where `ResetBelowMax = 6` in `OverkillOnlyFinish` CDO).
     - **`ReturnLowestAlcoholGlassToDeck`** (skill effect): scans board glasses, selects the first glass with strictly minimum `DrinkData.Alcohol`, and returns it to `DrinkDeck` (`AddDrinkToDeckRandom(..., false)`).
3. **Intoxication & TP updates**:
   - Unless `GA_Player_GodMode_Alcohol` tag is active (`0x144d9cb90`): `AlcoholCurrent = max(0, AlcoholCurrent + delta)`.
   - Stage thresholds: `ratio = clamp(AlcoholCurrent / AlcoholMax, 0.0, 1.0)` -> Stage `2` if `ratio > 0.6`, Stage `1` if `ratio > 0.2`, else Stage `0`.
   - If `delta > 0`: adds `delta` to `TotalAlcoholConsumed` and `RunAlcoholConsumed` (`0x144daa2d1..0x144daa2e3`, capped at `INT_MAX`).
   - Unless `GA_Player_GodMode_TP` tag is active (`0x144d9cbb0`): `TotalTP = clamp(TotalTP + tp_delta, 0, 3)`.
4. **Bust & Overkill**:
   - If `!bSkipBustCheck && AlcoholCurrent >= AlcoholMax`: sets `bBusted = true` and returns `false`.
   - For Bartender, `0x144df4a10` sets `bIsFamOverkill = 1` iff `Bartender.bBusted` and `Bartender.AlcoholCurrent - Bartender.AlcoholMax >= max(1, OverkillAlcoholMargin)` (`OverkillAlcoholMargin = 10`).

### 3.3 Coins, Deck Bonus, Costs, Gauge & Blessing Formulas

- **`CalcVictoryCoinReward` (`0x144ded2b0`)**:
  ```
  base = (Player.AlcoholCurrent + Bartender.AlcoholCurrent) * max(0, GameLevel.VictoryCoinMultiplier)
  if IsFamOverkill():
      overflow = max(0, Bartender.AlcoholCurrent - Bartender.AlcoholMax)
      base += overflow * max(0, MainGameRule.OverkillCoinPerAlcohol)   // OverkillCoinPerAlcohol = 5
  return ApplyCoinGainedMultiplier(clamp(base, 0, 2147483647))
  ```
  `ApplyCoinGainedMultiplier` applies `RoundFloorClamp(val, MainGameSubsystem.CoinGainedMultiplier, RoundCoinGainedMultiplier)`, where `CoinGainedMultiplier` is set to `2.0`/`3.0` by `Double`/`Triple` (`0x144dd3d64`).
- **`CalcDrinkDeckBonus` (`0x144decde0`)**:
  - Sums `Alcohol` (`+0x4c`, including `Double`/`Triple` scaling on `Water`) across `DrinkDeck`, adding `+5` for each special drink (`bIsSpecial != 0`).
  - Counts multiplicities by `Alcohol` value and takes `max_count`:
    - `max_count == 2`: `total = trunc(total * 1.5)`
    - `max_count == 3`: `total = total * 2`
  - Returns `RoundFloorClamp(total, MainGameSubsystem.CoinGainedMultiplier, RoundCoinGainedMultiplier)`.
- **`RerollCost` (`0x144df0c30`)**:
  - `base_reroll = (RoundSetting.RerollCostBaseOverride > 0) ? RerollCostBaseOverride : GameLevel.RerollCostBase`.
  - `paid = max(0, reroll_count - free_change_count)` where `free_change_count = GetFreeChangeCountPerTurn()` (base + soul bonus).
  - Returns `RoundFloorClamp(paid * base_reroll, CoinCostMultiplier, HardModifiers.DrinkRerollCostMultiplier)`.
- **`FamRuleChangeCost` (`0x144df1400`) & `PayFamRuleChangeCost` (`0x144df3310`)**:
  - Determines rule pair/single base cost (`Combo.ChangeCost` if active combo, or `RandomFamSkillPairCostPercent` = `70%` scaled pair cost if `bRandomPair`, else single rule `ChangeCost`). For table-defined rules (`ChangeCost != -1`, all Challenge Mode rules), uses that flat base cost (no `(change_count_this_turn + 1)` escalation; only the `ChangeCost == -1` fallback multiplies by `(change_count_this_turn + 1)`), and returns `RoundFloorClamp(val, CoinCostMultiplier, HardModifiers.FamRuleChangeCostMultiplier)`.
  - There is **no hardcoded 4-change cap**: `GA_MainGameState_SuggestChangeRules` only checks `GetCoin() < GetFamRuleChangeCost()` before disabling the change button.
- **`GetTrickUseCoinCost` (`0x144df1b70`)**:
  - Returns `0` unless `TrickUseCoinCost (+0x484) > 0` (set to `100` by `Trick Tax`); when active, returns `RoundFloorClamp(TrickUseCoinCost, CoinCostMultiplier, HardModifiers.TrickUseCoinCostMultiplier)`.
- **Effective Trick Rank & Required Alcohol (`0x144dce5f0`, `0x144dce9d0`, `0x144dcfcc8`, `0x144ded680`)**:
  - For `EBCS_RankRequiredAlcoholMode::Fixed`, rank thresholds come directly from `RankRequiredAlcohol[0..3]`, adjusted by `Brain Fog` (`+20`) and `Blessed Soul` (`-3`).
  - For `OffsetFromAlcoholMax` (`Pukey Kiss`), threshold is `max(0, AlcoholMax + rank_val) + BrainFog` — `Blessed Soul` (`-3`) is **ignored** (`0x144dce9d0`).
  - Effective rank is the highest rank whose adjusted threshold `<= Player.AlcoholCurrent`.
- **`IsTrickOveruseSelfDestructPending` (`0x144df2830`) & `SetAlcoholMax` (`0x144daafa0`)**:
  - `SetAlcoholMax` clamps `AlcoholMax (+0x12c)` to `>= 0` (not `>= 1`).
  - `DA_MainGameRule.SelfDestructUseCount (+0x280)` is unused in Ver.1.0.2; `IsTrickOveruseSelfDestructPending` and `0x144df0120` check only `SelfDestructTrick (+0x260) != null` and `Player->AlcoholMax (+0x12c) <= 0` (no Challenge Mode exclusion). When triggered, `CS_Battle_Glass_Wait_Select` runs `CS_EVENT_END06_00` (`SELF-POLLUTION`) immediate Game Over, ignoring remaining LP.
- **`GetBlessedAlcohol` (`0x144df0bb0`) & `BlessDrinkByDrinkID` (`0x144dec630`)**:
  - Each blessing increments drink's blessing count up to `16`.
  - Effective alcohol = `Drink.Alcohol << clamp(min(BlessCount, 16) - AppliedBlessingCount, 0, 16)`.
- **`GetCurrentFamAlcoholMax` (`0x144df0df0`)**:
  - Reads `GameLevel.Rounds[CurrentRoundIndex].FamAlcoholMax`, multiplies by `HardModifiers.FamAlcoholMaxMultiplier` (if `< 0`, defaults to `1.0`), rounds to nearest int (`RoundToInt`, `+0.5`), clamped `>= 1` (fallback `12`).
- **`OnBartenderDrinkedForFamRuleGauge` (`0x144df2fa0`)**:
  - Increments `FamRuleGauge` by `num_drinks * gauge_multiplier`, clamping visible `FamRuleGauge (+0x630)` to `3` while preserving overflow carryover (`+0x634`) across triggers at `FamRuleGaugeMax = 3` (`ResetFamRuleGauge` `0x144df5cd0`).
- **`SetupDrinkDeck` (`0x144df7710`) & `DrinkDeckPatterns`**:
  - Chooses a valid `(StrongDrinkCount, WeakDrinkCount)` pattern from `DrinkDeckPatterns` weighted by `Weight` (`(1S,2W):45, (2S,1W):45, (0S,3W):5, (3S,0W):5` or template subsets), draws weak/strong drinks honoring special-drink unlock/boost weights and `DrinkTransformRules` (e.g., `Hellmouth -> Water 30%`, `Hellmouth -> Hellspirytus 100%` when unlocked, plus Fam skill modifiers like `Chaser`, `Hellspirytus`, `Astaquila`, `Sudden Death`, `Armageddon`), then adds to `DrinkDeck`.
- **`GetFreeChangeCountPerTurn` (`0x144e2da80`) & `GetRerollCost` (`0x144df0c30`)**: resets `free_changes_left` at the start of every turn (`PlayDrinkToBoard`) to `1 + passive + round` bonuses (including Lose-shop `Cursed Soul` grants on retry), plus **`+1` extra free reroll on turns with active Fam rules**. In Ver.1.0.2, `SuggestChangeRules::K2_OnEndAbility` calls `AddCurrentTurn(1)` after `TransitionToNextState()` activates `NextState` first (`0x144e03940`): on non-rule turns `AbilityScopeLockCount == 1` defers `PlayDrinkToBoard` until after `AddCurrentTurn(1)`, whereas accepting a Fam rule invokes `TransitionToNextState()` from a delayed callback with `AbilityScopeLockCount == 0`, so `PlayDrinkToBoard` calls `GetRerollCost(0)` before `CurrentTurn` increments and the 1st reroll resets `cachedBaseCount = 1` (`delta = 0`).
- **`ChoiseSkillItem` (legacy / unused in V2)**: `TotalTP == 3` bonus skill choice is outside the active V2 turn loop (`DrawCard -> SuggestChangeRules -> ReduceAlcohol -> PlayDrinkToBoard`).

---

## 4. Game Balance Data Tables (`data/*.json`)

- **Drinks (`12` entries, `data/drinks.json`)**:
  - Base drinks: `Hellmouth` (ID `10`, Alc `+1`, TP `1`), `Hellquila` (ID `20`, Alc `+5`, TP `1`).
  - Transform-only non-special: `Water` (ID `30`, Alc `-3`, TP `1`, `bIgnorePerGlassAlcoholEffects = true`), `Hellspirytus` (ID `40`, Alc `+9`, TP `2`).
  - Special drinks unlocked by Souls (`AdditionalSkills` weights: `70% Check`, `20% Double-Fist`, `10% Cool Off` + guaranteed `AdditionalSpecialSkill`):
    - `Lucifabsinthe` (`50`, Alc `1`, TP `2` -> `Heaven or Hell`)
    - `Belphemead` (`60`, Alc `1`, TP `2` -> `Bell of Confusion`)
    - `Asmoretto` (`70`, Alc `1`, TP `3` -> `Pukey Kiss`)
    - `Satavodka` (`80`, Alc `5`, TP `0` -> `Breakthrough`)
    - `Mammotreau` (`90`, Alc `5`, TP `2` -> `Demon's Blessing`)
    - `Leviavit` (`100`, Alc `5`, TP `3` -> `Resetting Shot`)
    - `Beelzebourbon` (`110`, Alc `5`, TP `3` -> `Doping`)
    - `Astaquila` (`120`, Alc `1` placeholder, TP `3`, `bAlcoholFollowsBartender = true`, `bDrawOnlyByTransform = true`).
- **Levels (`5` game levels, `data/decks.json`)**:
  - Levels:
    - L1 (`FamAlcoholMax`: `6, 12, 18`), `RerollCostBase = 10`, `VicMult = 2`, `ComboBase = 0.0`, `5` Fam skills.
    - L2 (`36, 42, 48`), `RerollCostBase = 20`, `VicMult = 2`, `ComboBase = 0.4`, `7` Fam skills, `6` combos.
    - L3 (`66, 72, 78`), `RerollCostBase = 30`, `VicMult = 2`, `ComboBase = 0.7`, `11` Fam skills, `9` combos.
    - L4 (`108, 138, 168`), `RerollCostBase = 40`, `VicMult = 2`, `ComboBase = 1.0`, `14` Fam skills, `15` combos.
    - L5 Challenge (`99` rounds, `6..258`), `RerollCostBase = 50` (override `60` from round 11+), `VicMult = 2`, `ComboBase = 0.0`, `0` own Fam skills (runtime selects from the L1–L4 tables; `14` skills belong to L4).
- **Player Levels (`20` entries, `data/main_game_rule.json`)**:
  - `Level 1..20`: `AlcoholMax` scales `15..34`, `HandLimit` `2..7`, `LP` `0..3`, `SoulCapacity` `3..7`, `SoulVariety` `7..13`, `TrickCount` `0..2`, `XPToThisLevel` `0..125` (`XPToThisLevelHard` `0..191`).
- **Tricks (`10` active entries, `data/tricks.json`)**:
  - `10` active cards (IDs `1..10`, ranks `0..3`): `Check`, `Double-Fist`, `Cool Off`, `Demon's Blessing` (`x2..x5` glass ABV), `Bell of Confusion` (Fam drinks 2 glasses with `50/70/90/100%` success), `Breakthrough` (smash 1 glass + skip player pick + `0/50/100/2x100%` Check draw), `Doping` (gain 1 `Demon's Liver Lv.1..MAX` per glass drunk), `Heaven or Hell` (coinflip glass into Water/Hellspirytus at `100/50/25/10%` speed), `Pukey Kiss` (redirect turn intoxication to Fam + keep `0/1/2/3` Checks next draw), `Resetting Shot` (reroll hand + `0/25/50/100%` Check).
  - Passive buff/debuff cards (`CanSelect = false`, auto-remove after `2` turns) live internally in runtime state: `Demon's Liver` Lv.1..MAX (IDs `101..104`, `-1..-4` intoxication per drink) and `Bad Buzz` Lv.1..MAX (IDs `201..204`, `+1..+4` intoxication per drink).
- **Fam Rules (`19` entries, `data/fam_ai.json`)**:
  - Appears when `IsAppearConditionMet` (`0x144dce480`) passes: `bIsEnabled`, `RequiredFamAlcoholPercent`, `RequiredUnlockedSpecialDrinkCount`, and `RequiredUnlockedDrinks`.
  - Active rules: `1 Double` (2x coin/ABV/gauge), `2 Triple` (3x coin/ABV/gauge; extra gauge triggers next suggestion), `3 Water Chaser` (`+30%` -> Water), `4 Hellspirytus` (`100%` Hellmouth & `20%` strong -> Hellspirytus), `6 Astaquila` (`ReqFam%=50`, halves Fam's current intoxication on activation, `Hellquila -> Astaquila`), `7 Chaos Trick` (`ReqDrinks=2`, randomize non-buff/debuff hand), `8 Sudden Death` (restrict ABV to `{5, 9}`, also filtering `Resetting Shot`/`Chaos Trick` special draws), `9 Brain Fog` (`+20` required alcohol), `11 Armageddon` (Strong->Hellspirytus, Weak->Water `100%`), `12 Limit` (lock trick ID after filtering usable actives, falling back to all unsealed actives if 0 are usable, `0x4dd32a4`; `CheckRerollChance = 1/3`), `13 Demon's Decree` (`InvertAlcohol` on Fam), `14 Last Call` (`OverkillOnlyFinish`, `ResetBelowMax = 6`), `15 Hangover` (turn random non-`BadBuzz(201)` hand card into `Bad Buzz Lv.1`, `0x4dd5b6c`), `17 Femme's Blessing` (`PlayerMaxDownUnlessStronger`, `-10` player max for the round if Fam drank and `PlayerTurnAlc <= FamTurnAlc`), `18 Prohibition` (`SealRandomTricks`: `SealChance = 1/3`, `CheckSealChance = 0.25`; enabled but absent from L1–L4 tables), `19 Trick Tax` (`100 * CoinCostMultiplier` coins per trick).
  - Disabled rules (`bIsEnabled = false`): `5 Inferno Seven`, `10` (unnamed/empty), `16 Blind Shuffle`.
- **Souls (`54` entries, `data/souls.json`)**:
  - Common one-round buffs (`Blessed`, `Drunkard's`, `Miser's`, `Intolerant`, plus Lv.5 rate-boost souls), `2` guaranteed Special key souls (`Silver`, `Golden`), `7` Virtue `+5 MaxAlcohol` souls (`Charity`, `Courage`, `Faith`, `Hope`, `Justice`, `Order`, `Prudence`), `7` Sin series (`Lust`, `Gluttony`, `Greed`, `Sloth`, `Wrath`, `Envy`, `Pride`) I–IV unlocking special drinks & upgrading trick ranks `1..3`, `Lost Soul I..III` upgrading `Check`/`Double-Fist`/`Cool Off`, and `3` `Cursed Soul I..III` loss-triggered souls (`+5/+8/+12 MaxAlcohol` and `+1` free Change).

---

## 5. Fam Opponent AI

- **Runtime behavior (`GA_MainGameState_SelectGlassBartender`)**:
  - `Random Choice` calls `KismetMathLibrary::RandomIntegerInRange(0, GlassesOnBoard.len() - 1)` and selects uniformly at random among the remaining glasses on the board (corresponding to `GA_Fam_SelectGlass` `Array_Random`).
- **Dead / uncalled C++ AI (`BCS_BartenderSelectGlassAlgorithmDataAsset::SelectGlass`, `0x144d9d270`)**:
  - Cross-referencing `.text` shows `SelectGlass` (`AmarettoPickChance = 1.0`, `CenterGlassDegreeThreshold = 1`, etc.; omitted from clean `data/fam_ai.json`) has **zero runtime callers** in the Shipping build. Fam's glass choice is purely uniform random.

---

## 6. Hidden vs Public Information & AI / POMDP Formulation

- **Publicly observable**: Current `AlcoholCurrent`, `AlcoholMax`, `TotalTP`, `Coins`, `LP`, active Fam rule(s) & `FamRuleGauge`, remaining `DrinkDeck` composition & drank history, hand tricks & ranks, and the **multiset** of 3 glasses placed on the board during `PlayDrinkToBoard` before shuffling.
- **Hidden state**: The permutation mapping of those 3 glasses onto board slots `[0, 1, 2]` after `ShuffleDrinksOnBoard` (partially revealed by `Check`, `Demon's Blessing`, `Heaven or Hell`, or elimination when Player/Fam picks a glass).
- **Stochastic RNG nodes**:
  1. `SetupDrinkDeck`: pattern weights, special-drink unlock rolls, `DrinkTransformRules` probabilities.
  2. Board shuffle (`3!` permutations).
  3. Player-controlled Coin Flip / Spin speed (`Heaven or Hell`, `BustPlayer` LP coinflip in UI — modeled carefully or via skill/hit probability in simulation).
  4. Uniform random Fam glass selection from remaining `k in {2, 3}` glasses (`SelectGlassBartender`).
  5. Per-drink skill draw (`70/20/10` + trick proc probabilities like `Bell of Confusion` `50/70/90/100%` or `Prohibition` seal chance).
  6. Next Fam rule draw (`SuggestChangeRules` + combo rolls).
- **AI / Search Implications**: Because Fam plays uniformly at random over remaining glasses, the core bar duel is a **single-agent finite-horizon stochastic POMDP** with tiny belief state (`<= 6` glass permutations per turn). Belief-state tracking + expectimax / ISMCTS + `tch-rs` value/policy approximation can evaluate exact expected win probability, overkill coin EV, and TP-3 trick EV without needing opponent-modeling search.

---

## 7. Unknowns / Unverified Edge Cases

1. **`GA_MainGameState_BustBoth`**: Draw rematch in the same round (`Player.AlcoholCurrent = 0`, `Bartender.AlcoholCurrent = 0`, no LP loss, no shop), preserving `PersistentAlcoholMaxBonus` (`Cool Off`), `round_femme_penalty` (`Femme's Blessing`), and current hand, after paying base victory coins (`2 * (player + fam) * mult`, without overkill bonus).
2. **Spatial Search Mode Walkable Navigation**: Physical walkable room navigation (`MaxSearchAvailableCount = 4`, `RabbitAppearChance = 0.3`, `CoinRabbitChance = 0.5`, `TripDeathChance = 0.5`, `TripDeathChanceAfterAchieved = 0.05`) governs UI exploration; `BCS_SoulSubsystem` card draw & Challenge shop rules below are fully disassembled from C++.

---

## 8. Challenge Mode (`DA_GameLevel_05`), Shop & Verified Formulas

- **Soul Category Default (`BCS_SoulDataAsset`, `0x144d11fa0`)**:
  - `EBCS_SoulCategory` uses `Unique = 0`, `Common = 1`, `Special = 2` (`0x14792af38..0x14792af58`; default `+0x3c = 1` i.e. `Common`), giving `(11 Common, 2 Special, 41 Unique)` across `data/souls.json`.
  - Common souls may be purchased repeatedly across rounds (one-round buffs); Unique/Special souls can only be owned once.
- **Challenge Mode 99-Round Loop (`DA_GameLevel_05`)**:
  - `ChallengeInitialCoins = 300`, `VictoryCoinMultiplier = 2`, `SoulDropCount = 3`, `UniqueSoulDrawRate = 80`, `RerollCostBase = 50` (`60` from Round 11 via `RerollCostOverrides`).
  - **Challenge Skip Forbidden (`ChallengeSkipOptions`)**: Although `DA_GameLevel_05` defines tip-based round skips (`400` coins / `5` rounds, `800` coins / `10` rounds), skipping rounds is omitted from clean `data/*.json` and intentionally excluded from both the simulator and AI per project rules.
  - **Level-4 Milestone Bosses (`0x144e0add0`, `0x144e0c2c0`, `0x144e06a88..0x144e06ad5`, `0x144defd13 -> 0x144e09c20`)**: `Rounds[round - 1].InternalLevel` increments at rounds `{9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 99}` (`InternalLevel` `2..12`), setting `bChallengeBattleUsesLevel4` on first entry (`InternalLevel > ChallengeMaxStartedInternalLevel`) so `GetFamTableGameLevel()` returns **Level 4** (`14` skills, `15` combos, `ComboBase = 1.0`). Non-draw battle ends clear `bChallengeBattleUsesLevel4` while keeping `ChallengeMaxStartedInternalLevel`, so **retrying a milestone round after a loss falls back to its normal `FamTableLevel`** (e.g., Level 1 on Round 9), whereas **draw rematches skip that clear and preserve Level 4**. Non-milestone rounds use `Rounds[round - 1].FamTableLevel` (`1` in R1–26, `2` in R27–53, `3` in R54–98).
- **Player Level Progression (`StartChallengeFromTitle`, `0x144e08b50`, `0x144e0ea9c`, `0x144e05570`, `0x144e05e50`, `0x144e07e80`)**:
  - Challenge runs initialize at **Level 1** (`AlcoholMax = 15`, `HandLimit = 2`, `LP = 0`, `TrickCount = 0`, `TotalBattleXP = 0`, `RunAlcoholConsumed = 0`) and set the Challenge hard-XP-table flag (`UseHardXPTable = true`, `0x144e0ab40`), evaluating cumulative `XPToThisLevelHard` thresholds (`0, 33, 71, 115, 165, 222, ..., 1934` for Lv.1–20; `HardModifiers.XPMultiplier = 1.0`).
  - During rounds, positive net player intoxication (`delta > 0` in `DrinkerStatus::Drink`, `0x144daa2d1..0x144daa2e3`) increments `RunAlcoholConsumed` (retained across draw rematches and until `ShowLevelUp` settlement).
  - On both round victory (`CS_Battle_Win` -> `@ShowLevelUp`) and LP-lose retry (`CS_Search_StartFromLose` -> `@ShowLevelUp`), `WB_GameOver` calls `AddBattleXP(GetRunAlcoholConsumed())` (`0x144e05570`), converting `RunAlcoholConsumed` to `TotalBattleXP` and zeroing it immediately before Search Mode. On level-up, `ApplyPlayerLevelRow` (`0x144e05e50`) updates base `AlcoholMax` (preserving Soul passive bonuses and permanent `PersistentAlcoholMaxBonus` from `Cool Off` via `GetEffectiveAlcoholMax` `0x144e07e80`), `HandLimit`, `TrickCount`, `MaxLP`, and grants `current_lp = clamp(current_lp + max(0, new_max_lp - old_max_lp), 0, new_max_lp)`. Game Over (`LP == 0`) resets the run including level.
- **Round-Start Reset, Lose Retry & `END05` (`TripDeath`) (`0x144df4960`, `0x144d92b70`, `0x144df8240`, `0x144e10010`)**:
  - Victory / initial round start: resets `Player.AlcoholCurrent = 0`, `Fam.AlcoholCurrent = 0`, `FamRuleGauge = 0`, clears active Fam rules and hand, draws up to `clamp(Level.TrickCount + bonus, 0, 5)` (capped by `HandLimit`) initial tricks from unlocked base drinks' `AdditionalSkills`, then applies bought Common Souls' `NextRoundEffect`.
  - Defeat with `LP > 0` (`GA_SearchMode_Player_StartFromLose`): decrements `LP -= 1`, runs `CS_Search_StartFromLose` -> `ShowLevelUp` (`WB_GameOver` in `IsLevelUpOnly` mode settling `RunAlcoholConsumed -> AddBattleXP(...)`, which can immediately regain LP candles on level-up), sets `Fam.AlcoholCurrent = trunc(prev_Fam_Alcohol * 0.1)` in the search room, and grants `remaining_searches = 1` offering unowned `Lose`-triggered `Cursed Soul I..III` (`10` coins). Returning via `CS_Search_DoorToBar` calls standard battle start (`bIsDrawRestart == 0` at `0x144df8240`), resetting **both** sides to `0 / 0`, clearing temporary penalties, and dealing a fresh starting hand.
  - **`END05` (`DARLING DIED` / `TripDeath`)**: if the player suffered an overkill bust (`player_alcohol >= player_alcohol_max + OverkillAlcoholMargin`, default `+10`, `0x144df49b1`), returning through `CS_Search_DoorToBar` rolls `TripDeath` (`50%` before END05 is achieved, `5%` after END05 is achieved; no Challenge Mode exclusion), which triggers immediate Game Over ignoring remaining LP. The simulator conservatively models `TripDeathChance = 0.5`.
- **Deck Construction (`SetupDrinkDeck`, `0x144df7710`)**:
  - `DrinkDeckPatterns` entries specify `(StrongDrinkCount, WeakDrinkCount)` summing to `3` glasses per board (`(1S,2W):45`, `(2S,1W):45`, `(0S,3W):5`, `(3S,0W):5`). Within strong and weak tiers, it draws Base vs unlocked Special drinks (`50 * boost * SpecialDrinkRateMultiplier`), where the Base drink weight floor obeys `max(min(100 - N_special * 10, 100), BaseDrinkMinRate = 60)`, then shuffles the 3 glasses onto the board (`PlayDrinkToBoard`).
  - `DrinkTransformRules` are evaluated in order (active Fam rules before `MainGameRule` defaults); first matching rule transforms the glass with `rand(0..100) < Rate`. `Astaquila` locks its mirrored `Fam.AlcoholCurrent` at board/activation time (`0x144df6d40`, `0x144deb339`), before Fam drinks in `Cheer`.
- **Tricks, `HandCountDrawDecay`, `EffectiveRank` & `Heaven or Hell`**:
  - `HandCountDrawDecay` (`0x144dcfe70`): `base * clamp(decay, 0.0, 1.0).powi(count_in_hand)`.
  - `EffectiveRank` (`0x144dce5f0`): starts at Soul-upgraded rank `0..3` and decrements while `rank > 0 && Player.AlcoholCurrent < effective_threshold(skill, rank)` (`OffsetFromAlcoholMax` such as `Pukey Kiss`: `max(0, AlcoholMax + rank_val) + BrainFog`; `Blessed Soul` applies only to `Fixed`).
  - `Heaven or Hell` (`ID = 8`): in-game `WB_CoinFlip` lowers coin spin speed (`RotateSpeedPercent` `100% / 50% / 25% / 10%` across Lv.1–4). Modeled deterministically/pessimistically as player choosing desired face (`Water -3` vs `Hellspirytus +9`) with success probability **`[0.50, 0.70, 1.00, 1.00]`** across effective ranks `0..3`, resetting glass multiplier to `1.0` without revealing prior glass identity.
  - `Cool Off` (`ID = 3`): reduces `Player.AlcoholCurrent` (`-8/-8/-8/-10`) and **permanently** reduces `PersistentAlcoholMaxBonus` (`-3/-2/-1/-1` across the entire run, surviving level-ups, round transitions, retries, and draw rematches); reaching `Player.AlcoholMax <= 0` triggers `END06` (`SELF-POLLUTION`) immediate Game Over ignoring remaining LP (`SelfDestructUseCount = 3` is unused in Ver.1.0.2); `Double-Fist`, `Bell of Confusion` (see Section 2 item 4 for proc roll timing vs simulator marginalization), `Breakthrough` (`SelectGlass_RemoveGlass` + `SkipSelectGlass`), and `Pukey Kiss` end trick selection and transition immediately to `SelectGlassPlayer`. `Doping` (`ID = 7`) queues `Demon's Liver` cards into post-Cheer `DrawCardEffects` (`GA_MainGameState_DrawCard`).
  - Excess cards over `HandLimit` after `DrawCard` must be discarded for `+20` coins each (coins clamped `<= 999`). Note Blueprint-verified constants: `TrickTax` charges `TrickUseCoinCost = 100` coins per trick card, and `Hangover` turns a random non-`Bad Buzz Lv.1 (201)` hand card into `DA_SkillItemV2_0201` (`Bad Buzz Lv.1`, `0x144dd5b6c`).
- **Search Mode / Soul Shop (`0x144e2c080`, `0x144e2f600`, `0x144e2f820`, `0x144dcbee2`, `0x144e1b250`, `0x144e1b8d0`)**:
  - `SearchAvailableCount = clamp(1 + Player.AlcoholCurrent / 5, 1, 4)` on win (`1` on lose).
  - Acquiring a soul sets `bSkipNextSearchCost = 1` (`0x144e1b273`), and `ConsumeSearchCount` (`0x144e1b8d0..0x144e1b934`) clears that flag and returns **without decrementing `remaining_searches`**. Thus as long as `shop_searches_left >= 1`, players can purchase any affordable subset (0, 1, 2, or all 3 offers); the shop auto-closes only when all offers are bought or the player exits (`LeaveSoulShop`).
  - Draws `SoulDropCount = 3` non-duplicate offers: `UniqueSoulDrawRate = 80%` Unique vs `20%` Common (`DrawWeight` weighted without replacement).
  - Challenge Mode rejects souls with `GrantKeyItems.len() != 0` (`Silver` / `Gold` key souls) and bypasses campaign `AllowedGameLevels` / `RequiredUnlockedDrink` locks. Eligible Unique souls are grouped by `DrawSeriesID`, weighted by `max(DrawWeight)` per series, then chosen uniformly within the selected series.
- **Fam Rule Combos (`0x144df6270`)**:
  - `p_combo = clamp(ComboBase, 0, 1) * clamp(FamAlc / FamAlcMax, 0, 1)` on initial suggestion; paid rerolling of an active **combo** passes `bForceCombo = true` (`0x144df3370`, `0x144df654c`), drawing only from eligible combos until exhausted before falling back to singles. `WeightScaling`: `0 => 1.0`, `1 => clamp(FamAlc / FamAlcMax, 0, 1)`, `2 => 2.0 if 2 * FamAlc >= FamAlcMax else 1.0`.
- **Intentional Non-Native Simulator Guards & Scope**:
  - **No turn limit in `pukey-sim`**: `pukey-sim` stays pure Ver.1.0.2 with no forced turn defeat; outer loops stop on entering `turn_in_round >= 80`: evaluation, cliff, and critic-calibration loops track `stalled` separately from completed counts; PPO truncates and bootstraps via critic; distillation and perturbation warmups drop stalled rollouts/warmups without generating false defeat labels; and the smoke test (`sim_test.rs`) returns an explicit error on stall.
  - **`Bad Buzz 202..204` & `DiscardCardType`**: `Hangover` only creates `Bad Buzz Lv.1 (201)` in Ver.1.0.2 Challenge Mode, and `DiscardCardType` groups cards by `CardKind` to preserve the fixed `NUM_ACTIONS = 48` action space.

