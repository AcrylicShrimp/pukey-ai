# PukeyHelper — Fair-Play AI In-Game Advisor Mod

Real-time **Belief Expectimax Search** advisor for **PUKEY GODDESS SHOT TRICK** (`99-Round Challenge Mode`, UE 5.8).

## Highlights

- **Zero separate server**: drop one mod folder into RE-UE4SS and launch the game normally via Steam.
- **Zero system DLL proxying**: loads its pure-Rust LibTorch-free engine (`pukey_helper.dll`) cleanly inside the RE-UE4SS mod directory via standard Lua `package.loadlib` without calling unstable Lua C API symbols.
- **In-engine HUD overlay**: displays the 4-Head evaluation bar (`P(round)`, `E[rem]`, `P(R99 Clear)`, `P(Zero-Death)`), Best Action + Top-3 comparisons, per-glass Bayesian belief probabilities, and Soul Shop bundle optimization.
- **Strict Fair-Play**:
  - Never reads hidden post-shuffle glass identities (`DrinkData` is only read pre-shuffle as an unordered multiset, or post-shuffle after `bIsOpenedToPlayer` / `bIsKnownToPlayer` is true).
  - Never spoils uninspected Soul Shop spots (`0/3` -> `3/3` scan gating until you walk up to each inspectable spot, with optional `F7` partial override).

## Installation

1. Install **RE-UE4SS (`experimental-latest`)** into the game binaries folder (next to the shipping `.exe`).
2. Extract `PukeyHelper-windows.zip` so that the mod resides at:
   `<GameDir>/Bacchus/Binaries/Win64/ue4ss/Mods/PukeyHelper/`
   (Verify `enabled.txt`, `config.json`, and `Scripts/{main.lua, json.lua, pukey_helper.dll}` are inside).
3. Place your local `data/*.json` tables (not distributed in this repository) under:
   `<GameDir>/Bacchus/Binaries/Win64/ue4ss/Mods/PukeyHelper/data/`
4. Download **`model.pukey`** (`v8_champion.pukey`) from the GitHub Releases page (`v8-champion` tag) and place it at:
   `<GameDir>/Bacchus/Binaries/Win64/ue4ss/Mods/PukeyHelper/model.pukey`
5. Launch the game normally from Steam and start **Challenge Mode**.

## Hotkeys & Configuration

- **`F8`**: Toggle HUD overlay on/off
- **`F7`**: Force Shop recommendation from currently inspected Souls (`< 3/3`)
- **`F9`**: Write live reflection diagnostics to `runtime/lua_diag.log`
- **`config.json`**:
  - `enabled` (`true` / `false`): enable/disable the background Rust engine
  - `poll_ms` (`20`): state polling interval in milliseconds
  - `hoh_hit_prob` (optional `[r0, r1, r2, r3]` float array): override Heaven or Hell coinflip success probabilities per rank (defaults to `[0.50, 0.70, 1.00, 1.00]`)
