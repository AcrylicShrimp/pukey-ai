# PukeyHelper — Fair-Play AI In-Game Advisor Mod

Real-time **Belief Expectimax Search** advisor for **PUKEY GODDESS SHOT TRICK** (`99-Round Challenge Mode`, UE 5.8).

## Highlights

- **Zero separate server**: drop one mod folder into RE-UE4SS and launch the game normally via Steam.
- **Zero system DLL proxying**: loads its pure-Rust LibTorch-free engine (`pukey_helper.dll`) cleanly inside the RE-UE4SS mod directory via standard Lua `package.loadlib` without calling unstable Lua C API symbols.
- **Transparent Win32 HUD overlay**: displays the 4-Head evaluation bar (`P(round)`, `E[rem]`, `P(R99 Clear)`, `P(Zero-Death)`), Best Action + Top-3 comparisons, per-glass Bayesian belief probabilities, and Soul Shop bundle optimization.
- **Strict Fair-Play**:
  - Never reads hidden post-shuffle glass identities (`DrinkData` is only read pre-shuffle as an unordered multiset, or post-shuffle after `bIsOpenedToPlayer` is true).
  - Never spoils uninspected Soul Shop spots (`0/3` -> `3/3` scan gating until you walk up to each inspectable spot, with optional `F7` partial override).

## Installation

1. Install **RE-UE4SS (`experimental-latest`)** into `<GameDir>/PUKEY_GODDESS_SHOT_TRICK/Binaries/Win64/` (next to `PUKEY_GODDESS_SHOT_TRICK-Win64-Shipping.exe`).
2. Extract `PukeyHelper-windows.zip` (whose archive root is `ue4ss/`) directly into `<GameDir>/PUKEY_GODDESS_SHOT_TRICK/Binaries/Win64/` so that the mod resides at:
   `<GameDir>/PUKEY_GODDESS_SHOT_TRICK/Binaries/Win64/ue4ss/Mods/PukeyHelper/`
   (Verify `enabled.txt`, `config.json`, and `Scripts/{main.lua, json.lua, pukey_helper.dll}` are inside — clean numeric balance tables are embedded in `pukey_helper.dll`. If `enabled.txt` auto-discovery is disabled in your RE-UE4SS settings, also add `PukeyHelper : 1` to `ue4ss/Mods/mods.txt`.)
3. Download a **`v12`** `.pukey` model file from the GitHub Releases page (`v12` tag):
   - **`pukey_v12_student.pukey`** (`STUDENT_256`): compact model for lower CPU search latency.
   - **`pukey_v12_teacher.pukey`** (`TEACHER_512`): larger model for maximum playing strength.

   Place it in `<GameDir>/PUKEY_GODDESS_SHOT_TRICK/Binaries/Win64/ue4ss/Mods/PukeyHelper/` and either rename it to `model.pukey` or set `"model"` in `config.json` (restart the game to switch models). `v12` uses `.pukey` format v2 and requires the `v12` `PukeyHelper-windows.zip`.
4. Run the game in **Borderless Fullscreen** or **Windowed** mode (so the topmost transparent Win32 HUD overlay displays cleanly) and start **Challenge Mode**.

## Hotkeys & Configuration

- **`F8`**: Toggle HUD overlay on/off
- **`F7`**: Force Shop recommendation from currently inspected Souls (`< 3/3`)
- **`F9`**: Write live reflection diagnostics to `runtime/lua_diag.log`
- **`config.json`**:
  - `enabled` (`true` / `false`): enable/disable the background Rust engine
  - `poll_ms` (`20`): state polling interval in milliseconds
  - `model` (`"model.pukey"`): path to the `.pukey` weights file, relative to `Mods/PukeyHelper/` or absolute; supports both `STUDENT_256` and `TEACHER_512` architectures without code changes
  - `hoh_hit_prob` (optional `[r0, r1, r2, r3]` float array): override Heaven or Hell coinflip success probabilities per rank (defaults to `[0.50, 0.70, 1.00, 1.00]`)
