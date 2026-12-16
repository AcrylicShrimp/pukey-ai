-- PUKEY GODDESS SHOT TRICK (99-Round Challenge Mode) Fair-Play AI Helper
-- RE-UE4SS Lua 5.4 mod:
--   1. Spawns pure-Rust LibTorch-free `pukey_helper.dll` via `package.loadlib` (zero Lua C API calls).
--   2. Reads public UE5.8 subsystems & GameplayAbilities with strict Fair-Play guards
--      (never inspects post-shuffle hidden glasses or uninspected Soul Shop spots).
--   3. Draws an in-engine HUD overlay via `AHUD:ReceiveDrawHUD`.

local function normalize_dir(path)
    return path:gsub("\\", "/")
end

local function get_scripts_dir()
    local src = debug.getinfo(1, "S").source or ""
    if src:sub(1, 1) == "@" then
        src = src:sub(2)
    end
    src = normalize_dir(src)
    return src:match("^(.*/)") or "./"
end

local SCRIPTS_DIR = get_scripts_dir()
local MOD_ROOT = SCRIPTS_DIR:gsub("Scripts/$", "")
local RUNTIME_DIR = MOD_ROOT .. "runtime/"
local STATE_PATH = RUNTIME_DIR .. "state.json"
local STATE_TMP_PATH = RUNTIME_DIR .. "state.tmp"
local ADVICE_PATH = RUNTIME_DIR .. "advice.json"
local DIAG_PATH = RUNTIME_DIR .. "lua_diag.log"

-- Ensure runtime directory exists on Windows/Wine before writing state or logs.
pcall(function()
    if os.execute then
        local win_rt = RUNTIME_DIR:gsub("/", "\\"):gsub("\\$", "")
        os.execute('cmd /c if not exist "' .. win_rt .. '" mkdir "' .. win_rt .. '" >nul 2>nul')
    end
end)

local json = dofile(SCRIPTS_DIR .. "json.lua")
local UEHelpers = nil
pcall(function()
    UEHelpers = require("UEHelpers")
end)

local function log_diag(msg)
    pcall(function()
        local f = io.open(DIAG_PATH, "a")
        if f then
            f:write(string.format("[%s] %s\n", os.date("%H:%M:%S"), tostring(msg)))
            f:close()
        end
    end)
end

-- Load and start the pure-Rust advisor worker thread inside pukey_helper.dll.
local dll_ok, dll_err = pcall(function()
    local dll_path = SCRIPTS_DIR .. "pukey_helper.dll"
    local init_fn, err = package.loadlib(dll_path, "pukey_start")
    if not init_fn then
        error("package.loadlib failed for " .. dll_path .. ": " .. tostring(err))
    end
    init_fn()
end)
if not dll_ok then
    log_diag("DLL load error: " .. tostring(dll_err))
    print("[PukeyHelper] ERROR loading pukey_helper.dll: " .. tostring(dll_err))
else
    print("[PukeyHelper] Loaded pukey_helper.dll background advisor engine")
end

-- Runtime state tracked strictly from player-observable events.
local tracker = {
    enabled_hud = true,
    seq = 0,
    phase = "BoardReroll",
    board_gen = 0,
    is_shuffled = false,
    pre_shuffle_drinks = nil, -- sorted multiset {id1, id2, id3} captured before shuffle
    overridden_slots = {},    -- [slot0_based] = true when replaced by Heaven or Hell
    last_known_ids = {},      -- [slot0_based] = drink_id for change detection
    hoh_window_active = false,
    reroll_count = 0,
    fam_change_count = 0,
    shop_is_lose = false,
    shop_saw_assignments = false,
    shop_force_advise = false,
    shop_slot_order = {},     -- preserves stable slot order 0..2 by InteractPointID
    shop_scanned_by_point = {}, -- [point_id] = soul_id (ONLY populated after interaction)
    last_round = 0,
    last_state_json = nil,
    cached_advice = nil,
    advice_mtime_tag = "",
    hud_draw_err_logged = false,
    hooks_installed = {},
    subsystems = {},
}

local function safe_get(obj, prop)
    if not obj then
        return nil
    end
    local ok, val = pcall(function()
        if obj.IsValid and not obj:IsValid() then
            return nil
        end
        return obj[prop]
    end)
    if ok then
        return val
    end
    return nil
end

local function is_valid_uobj(obj)
    if not obj then
        return false
    end
    local ok, res = pcall(function()
        if obj.IsValid then
            return obj:IsValid()
        end
        return true
    end)
    return ok and res == true
end

local function find_subsystem(class_short_name)
    local cached = tracker.subsystems[class_short_name]
    if is_valid_uobj(cached) then
        return cached
    end
    local found = nil
    pcall(function()
        if FindFirstOf then
            found = FindFirstOf(class_short_name)
        end
    end)
    if is_valid_uobj(found) then
        tracker.subsystems[class_short_name] = found
        return found
    end
    return nil
end

local function safe_fname_str(v)
    if v == nil then
        return nil
    end
    local s = nil
    pcall(function()
        if type(v) == "string" then
            s = v
        elseif v.ToString then
            s = v:ToString()
        else
            s = tostring(v)
        end
    end)
    if s and s ~= "None" and s ~= "" then
        return s
    end
    return nil
end

local function foreach_tarray(arr, fn)
    if not arr then
        return
    end
    local ok = pcall(function()
        if arr.ForEach then
            arr:ForEach(function(idx, elem)
                local val = nil
                local ok_e, e = pcall(function() return elem:get() end)
                if ok_e then val = e else val = elem end
                fn(idx, val)
            end)
        else
            for i = 1, #arr do
                fn(i, arr[i])
            end
        end
    end)
    return ok
end

local function foreach_tmap(mp, fn)
    if not mp then
        return
    end
    pcall(function()
        if mp.ForEach then
            mp:ForEach(function(k, v)
                local kv = k
                local vv = v
                pcall(function() kv = k:get() end)
                pcall(function() vv = v:get() end)
                fn(kv, vv)
            end)
        end
    end)
end

local function read_glasses_array(main_sub)
    local handler = safe_get(main_sub, "GlassPlacementHandler")
    if not is_valid_uobj(handler) then
        return {}
    end
    local glasses_arr = safe_get(handler, "GlassesOnBoard")
    local list = {}
    foreach_tarray(glasses_arr, function(_, g)
        if is_valid_uobj(g) then
            list[#list + 1] = g
        end
    end)
    return list
end

local function capture_pre_shuffle_drinks(main_sub)
    if tracker.is_shuffled then
        return
    end
    local glasses = read_glasses_array(main_sub)
    if #glasses < 3 then
        return
    end
    local ids = {}
    for i = 1, 3 do
        local d_asset = safe_get(glasses[i], "DrinkData")
        local d_id = safe_get(d_asset, "DrinkID")
        if type(d_id) ~= "number" or d_id <= 0 then
            return
        end
        ids[i] = math.floor(d_id)
    end
    table.sort(ids)
    tracker.pre_shuffle_drinks = ids
end

local function reset_board_state(bump_gen)
    if bump_gen then
        tracker.board_gen = tracker.board_gen + 1
    end
    tracker.is_shuffled = false
    tracker.pre_shuffle_drinks = nil
    tracker.overridden_slots = {}
    tracker.last_known_ids = {}
    tracker.hoh_window_active = false
end

local function on_new_shop_room(is_lose)
    tracker.phase = "SoulShop"
    tracker.shop_is_lose = is_lose
    tracker.shop_saw_assignments = false
    tracker.shop_force_advise = false
    tracker.shop_slot_order = {}
    tracker.shop_scanned_by_point = {}
    tracker.reroll_count = 0
    tracker.fam_change_count = 0
end

local function hook_once(fn_path, pre_cb, post_cb)
    if tracker.hooks_installed[fn_path] then
        return true
    end
    local ok, err = pcall(function()
        if post_cb then
            RegisterHook(fn_path, pre_cb, post_cb)
        else
            RegisterHook(fn_path, pre_cb)
        end
    end)
    if ok then
        tracker.hooks_installed[fn_path] = true
        return true
    end
    return false, err
end

local function install_gameplay_hooks()
    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_PlayDrinkToBoard.GA_MainGameState_PlayDrinkToBoard_C:K2_ActivateAbility",
        function()
            local prev_phase = tracker.phase
            if prev_phase == "BoardReroll" or prev_phase == "TrickPhase" or prev_phase == "SelectGlass" then
                if prev_phase == "BoardReroll" and tracker.pre_shuffle_drinks ~= nil then
                    tracker.reroll_count = tracker.reroll_count + 1
                end
            else
                tracker.reroll_count = 0
                tracker.fam_change_count = 0
            end
            tracker.phase = "BoardReroll"
            reset_board_state(true)
        end,
        function()
            local main_sub = find_subsystem("BCS_MainGameSubsystem")
            if main_sub then
                capture_pre_shuffle_drinks(main_sub)
            end
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_PlayDrinkToBoard.GA_MainGameState_PlayDrinkToBoard_C:K2_OnEndAbility",
        function()
            local main_sub = find_subsystem("BCS_MainGameSubsystem")
            if main_sub then
                capture_pre_shuffle_drinks(main_sub)
            end
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_ShuffleDrinksOnBoard.GA_MainGameState_ShuffleDrinksOnBoard_C:K2_ActivateAbility",
        function()
            -- Pre-shuffle hook fires BEFORE glass positions are shuffled.
            local main_sub = find_subsystem("BCS_MainGameSubsystem")
            if main_sub and not tracker.pre_shuffle_drinks then
                capture_pre_shuffle_drinks(main_sub)
            end
            if tracker.board_gen == 0 then
                tracker.board_gen = 1
            end
            tracker.is_shuffled = true
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_SelectTrickCard.GA_MainGameState_SelectTrickCard_C:K2_ActivateAbility",
        function()
            tracker.phase = "TrickPhase"
            tracker.hoh_window_active = false
            tracker.is_shuffled = true
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_SelectGlassPlayer.GA_MainGameState_SelectGlassPlayer_C:K2_ActivateAbility",
        function()
            tracker.phase = "SelectGlass"
            tracker.hoh_window_active = false
            tracker.is_shuffled = true
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_DrawCard.GA_MainGameState_DrawCard_C:K2_ActivateAbility",
        function()
            local prog_sub = find_subsystem("BCS_PlayerProgressSubsystem")
            local soul_sub = find_subsystem("BCS_SoulSubsystem")
            if prog_sub then
                local hand = safe_get(prog_sub, "CurrentSkillItems")
                local base_lim = safe_get(prog_sub, "BaseHandLimit") or 2
                local passive_lim = 0
                if soul_sub then
                    local pt = safe_get(soul_sub, "CachedPassiveTotals")
                    passive_lim = safe_get(pt, "HandLimitBonus") or 0
                end
                local cnt = 0
                foreach_tarray(hand, function() cnt = cnt + 1 end)
                if cnt > (base_lim + passive_lim) then
                    tracker.phase = "DiscardExcess"
                end
            end
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_ChoiseSkillItem.GA_MainGameState_ChoiseSkillItem_C:K2_ActivateAbility",
        function()
            tracker.phase = "DiscardExcess"
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_SuggestChangeRules.GA_MainGameState_SuggestChangeRules_C:K2_ActivateAbility",
        function()
            if tracker.phase == "FamRuleSuggest" then
                tracker.fam_change_count = tracker.fam_change_count + 1
            else
                tracker.fam_change_count = 0
            end
            tracker.phase = "FamRuleSuggest"
        end
    )

    -- Track Heaven or Hell override target so it does NOT corrupt original BoardBelief slot probs.
    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/SkillItem/Skill/Ability/GA_SkillEffect_SelectGlass_ChangeDrinkByCoinflip.GA_SkillEffect_SelectGlass_ChangeDrinkByCoinflip_C:K2_ActivateAbility",
        function()
            tracker.hoh_window_active = true
        end,
        function(ctx)
            pcall(function()
                local ability = ctx:get()
                local sel_glass = safe_get(ability, "Selected Glass")
                local main_sub = find_subsystem("BCS_MainGameSubsystem")
                if is_valid_uobj(sel_glass) and main_sub then
                    local glasses = read_glasses_array(main_sub)
                    for i = 1, 3 do
                        if glasses[i] == sel_glass then
                            tracker.overridden_slots[i - 1] = true
                        end
                    end
                end
            end)
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/SkillItem/Skill/Ability/GA_SkillEffect_SelectGlass_ChangeDrinkByCoinflip.GA_SkillEffect_SelectGlass_ChangeDrinkByCoinflip_C:Change Drink",
        function(ctx)
            tracker.hoh_window_active = true
            pcall(function()
                local ability = ctx:get()
                local sel_glass = safe_get(ability, "Selected Glass")
                local main_sub = find_subsystem("BCS_MainGameSubsystem")
                if is_valid_uobj(sel_glass) and main_sub then
                    local glasses = read_glasses_array(main_sub)
                    for i = 1, 3 do
                        if glasses[i] == sel_glass then
                            tracker.overridden_slots[i - 1] = true
                        end
                    end
                end
            end)
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/SkillItem/Skill/Ability/GA_SkillEffect_SelectGlass_ChangeDrinkByCoinflip.GA_SkillEffect_SelectGlass_ChangeDrinkByCoinflip_C:K2_OnEndAbility",
        function()
            tracker.hoh_window_active = false
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/Search/Player/Ability/GA_SearchMode_Player_StartFromWin.GA_SearchMode_Player_StartFromWin_C:K2_ActivateAbility",
        function()
            on_new_shop_room(false)
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/Search/Player/Ability/GA_SearchMode_Player_StartFromLose.GA_SearchMode_Player_StartFromLose_C:K2_ActivateAbility",
        function()
            on_new_shop_room(true)
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_BustBartender.GA_MainGameState_BustBartender_C:K2_ActivateAbility",
        function()
            local prog_sub = find_subsystem("BCS_PlayerProgressSubsystem")
            local rnd = safe_get(prog_sub, "CurrentRound") or 0
            if rnd >= 98 then
                tracker.phase = "TerminalCleared"
            end
        end
    )

    hook_once(
        "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_GameOver.GA_MainGameState_GameOver_C:K2_ActivateAbility",
        function()
            tracker.phase = "TerminalFailed"
        end
    )
end

-- Read Soul Shop interacted offers strictly without peeking uninspected assignments.
local function read_shop_state(soul_sub, search_sub)
    local is_lose = tracker.shop_is_lose
    local searches_left = 0
    local total_offers = json.null

    if is_valid_uobj(search_sub) then
        local won = safe_get(search_sub, "bIsWon")
        if won ~= nil then
            is_lose = not won
        end
        local rem = safe_get(search_sub, "CurrentCanSearchCount")
        if type(rem) == "number" then
            searches_left = rem
        end

        -- Build SearchAssignments lookup keyed by InteractPointID enum value.
        local assignments = {}
        local raw_map = safe_get(soul_sub, "SearchAssignments")
        foreach_tmap(raw_map, function(k, v)
            local sid = safe_fname_str(v)
            if type(k) == "number" and sid then
                assignments[k] = sid
            end
        end)

        local active_slots = {}
        local current_obj = safe_get(search_sub, "CurrentInteractingObject")
        local inter_objs = safe_get(search_sub, "InteractObjects")
        foreach_tarray(inter_objs, function(_, obj)
            if is_valid_uobj(obj) then
                local pt_id = safe_get(obj, "InteractPointID")
                local interacted = safe_get(obj, "bIsInteracted") == true or (current_obj == obj)
                if type(pt_id) == "number" and pt_id > 0 and assignments[pt_id] then
                    -- Register deterministic slot index in order of InteractObjects.
                    local known_idx = nil
                    for s_i, existing_pt in ipairs(tracker.shop_slot_order) do
                        if existing_pt == pt_id then
                            known_idx = s_i
                            break
                        end
                    end
                    if not known_idx and #tracker.shop_slot_order < 3 then
                        tracker.shop_slot_order[#tracker.shop_slot_order + 1] = pt_id
                    end
                    active_slots[pt_id] = true
                    if interacted then
                        tracker.shop_scanned_by_point[pt_id] = assignments[pt_id]
                    end
                end
            end
        end)

        -- Count remaining offers when assignments exist.
        local active_cnt = 0
        for _ in pairs(active_slots) do
            active_cnt = active_cnt + 1
        end
        if active_cnt > 0 then
            tracker.shop_saw_assignments = true
            total_offers = math.min(active_cnt, 3)
        elseif tracker.shop_saw_assignments then
            total_offers = 0
        end
    end

    local scanned_ids = {}
    for s = 1, 3 do
        local pt = tracker.shop_slot_order[s]
        if pt and tracker.shop_scanned_by_point[pt] then
            scanned_ids[s] = tracker.shop_scanned_by_point[pt]
        else
            scanned_ids[s] = json.null
        end
    end
    return is_lose, searches_left, total_offers, scanned_ids
end

local function build_round_modifiers(totals_struct)
    local boosts = json.object()
    local res = json.object({
        alcohol_max_bonus = safe_get(totals_struct, "AlcoholMaxBonus") or 0,
        free_change_bonus = safe_get(totals_struct, "FreeChangeCountBonus") or 0,
        hand_limit_bonus = safe_get(totals_struct, "HandLimitBonus") or 0,
        req_alcohol_offset = safe_get(totals_struct, "RequiredAlcoholOffset") or 0,
        coin_multiplier = safe_get(totals_struct, "CoinGainedMultiplier") or 1.0,
        drink_boosts = boosts,
    })
    local raw_boosts = safe_get(totals_struct, "SpecialDrinkRateMultipliers")
    foreach_tmap(raw_boosts, function(k, v)
        if type(k) == "number" and type(v) == "number" and v > 1.0001 then
            boosts[tostring(math.floor(k))] = v
        end
    end)
    return res
end

local function build_live_snapshot()
    local main_sub = find_subsystem("BCS_MainGameSubsystem")
    local prog_sub = find_subsystem("BCS_PlayerProgressSubsystem")
    local soul_sub = find_subsystem("BCS_SoulSubsystem")
    local search_sub = find_subsystem("BCS_SearchModeSubsystem")
    if not is_valid_uobj(main_sub) or not is_valid_uobj(prog_sub) then
        return nil
    end

    -- Detect Excess Hand Discard dynamically even if hook missed DrawCard.
    local hand_arr = safe_get(prog_sub, "CurrentSkillItems")
    local base_hand_limit = safe_get(prog_sub, "BaseHandLimit") or 2
    local passive_totals_obj = is_valid_uobj(soul_sub) and safe_get(soul_sub, "CachedPassiveTotals") or nil
    local passive_hand_bonus = safe_get(passive_totals_obj, "HandLimitBonus") or 0
    local hand_limit = math.max(1, math.min(10, base_hand_limit + passive_hand_bonus))

    local hand = {}
    foreach_tarray(hand_arr, function(_, card)
        if is_valid_uobj(card) then
            local sk_id = safe_get(card, "SkillItemID")
            if type(sk_id) == "number" and sk_id > 0 then
                local auto_rm = safe_get(card, "bAutoRemove") == true
                local rem = auto_rm and (safe_get(card, "AutoRemoveRemainTurn") or -1) or -1
                hand[#hand + 1] = {
                    skill_id = math.floor(sk_id),
                    remain_turns = math.floor(rem),
                    sealed = safe_get(card, "bIsSealed") == true,
                }
            end
        end
    end)

    -- Refresh round tracking & detect Challenge Mode 1-based round number.
    local raw_round = safe_get(prog_sub, "CurrentRound") or 0
    local round = math.max(1, math.min(99, raw_round))
    pcall(function()
        if main_sub.GetCurrentRoundNumber then
            local r = main_sub:GetCurrentRoundNumber()
            if type(r) == "number" and r >= 1 then
                round = math.floor(r)
            end
        end
    end)
    if round ~= tracker.last_round then
        tracker.last_round = round
        tracker.reroll_count = 0
        tracker.fam_change_count = 0
    end

    if not tracker.is_shuffled and tracker.phase == "BoardReroll" then
        capture_pre_shuffle_drinks(main_sub)
    end

    local effective_phase = tracker.phase
    if #hand > hand_limit and (effective_phase == "BoardReroll" or effective_phase == "TrickPhase") then
        effective_phase = "DiscardExcess"
    end

    local player = safe_get(main_sub, "Player")
    local bartender = safe_get(main_sub, "Bartender")
    local p_status = is_valid_uobj(player) and safe_get(player, "DrinkerStatus") or nil
    local b_status = is_valid_uobj(bartender) and safe_get(bartender, "DrinkerStatus") or nil

    local p_alc = safe_get(p_status, "AlcoholCurrent") or 0
    local p_alc_max = safe_get(p_status, "AlcoholMax") or safe_get(prog_sub, "CurrentAlcoholMax") or 15
    local f_alc = safe_get(b_status, "AlcoholCurrent") or 0
    local f_alc_max = safe_get(b_status, "AlcoholMax")

    local lp = safe_get(prog_sub, "CurrentLP") or 0
    local max_lp = safe_get(prog_sub, "CurrentMaxLP") or 0
    local total_busts = math.max(0, max_lp - lp)

    local unlocked_drinks = {}
    foreach_tarray(safe_get(prog_sub, "UnlockedDrinks"), function(_, d_asset)
        local d_id = safe_get(d_asset, "DrinkID")
        if type(d_id) == "number" and d_id > 0 then
            unlocked_drinks[#unlocked_drinks + 1] = math.floor(d_id)
        end
    end)

    local skill_ranks = json.object()
    foreach_tmap(safe_get(prog_sub, "SkillItemRanks"), function(k, v)
        if type(k) == "number" and type(v) == "number" and v > 0 then
            skill_ranks[tostring(math.floor(k))] = math.floor(v)
        end
    end)

    local owned_souls = {}
    if is_valid_uobj(soul_sub) then
        foreach_tmap(safe_get(soul_sub, "AcquiredSoulCounts"), function(k, v)
            local sid = safe_fname_str(k)
            if sid and type(v) == "number" and v > 0 then
                owned_souls[#owned_souls + 1] = sid
            end
        end)
    end

    local active_fam = {}
    foreach_tarray(safe_get(main_sub, "CurrentFamSkills"), function(_, fa)
        local fid = safe_get(fa, "SkillItemID")
        if type(fid) == "number" and fid > 0 then
            active_fam[#active_fam + 1] = math.floor(fid)
        end
    end)

    local pending_fam = {}
    local p1 = safe_get(safe_get(main_sub, "PendingNextFamSkill"), "SkillItemID")
    local p2 = safe_get(safe_get(main_sub, "PendingNextFamSkillPartner"), "SkillItemID")
    if type(p1) == "number" and p1 > 0 then pending_fam[#pending_fam + 1] = math.floor(p1) end
    if type(p2) == "number" and p2 > 0 then pending_fam[#pending_fam + 1] = math.floor(p2) end

    -- Glasses: strictly Fair-Play! NEVER read DrinkID post-shuffle unless opened or known.
    local raw_glasses = read_glasses_array(main_sub)
    local glasses = {}
    local first_player_pick = json.null
    for s = 1, 3 do
        local g = raw_glasses[s]
        if is_valid_uobj(g) then
            local sel_by = safe_get(g, "SelectedBy")
            local intact = not is_valid_uobj(sel_by)
            if sel_by == player then
                first_player_pick = s - 1
            end
            local opened = (safe_get(g, "bIsOpenedToPlayer") == true) or (safe_get(g, "bIsKnownToPlayer") == true)
            local eff = safe_get(g, "EffectToDrink")
            local mult = math.max(1, math.floor((safe_get(eff, "Multiplier") or 1.0) + 0.5))

            local known_id = json.null
            local ovr_id = json.null
            if opened then
                local d_id = safe_get(safe_get(g, "DrinkData"), "DrinkID")
                if type(d_id) == "number" and d_id > 0 then
                    d_id = math.floor(d_id)
                    local slot0 = s - 1
                    if tracker.overridden_slots[slot0] or tracker.hoh_window_active then
                        tracker.overridden_slots[slot0] = true
                        ovr_id = d_id
                    elseif tracker.last_known_ids[slot0] and tracker.last_known_ids[slot0] ~= d_id then
                        -- Drink changed after already being known -> Heaven or Hell override.
                        tracker.overridden_slots[slot0] = true
                        ovr_id = d_id
                    else
                        tracker.last_known_ids[slot0] = d_id
                        known_id = d_id
                    end
                end
            end

            glasses[s] = {
                intact = intact,
                opened = opened,
                mult = mult,
                known_drink_id = known_id,
                overridden_drink_id = ovr_id,
            }
        else
            glasses[s] = {
                intact = false,
                opened = false,
                mult = 1,
                known_drink_id = json.null,
                overridden_drink_id = json.null,
            }
        end
    end

    local dealt_ids = { json.null, json.null, json.null }
    if tracker.pre_shuffle_drinks and #tracker.pre_shuffle_drinks == 3 then
        dealt_ids = {
            tracker.pre_shuffle_drinks[1],
            tracker.pre_shuffle_drinks[2],
            tracker.pre_shuffle_drinks[3],
        }
    end

    local rest = safe_get(main_sub, "TrickUseRestriction")
    local locked_id = safe_get(main_sub, "FirstUsedTrickSkillItemID")
    if not (safe_get(rest, "bLockToFirstUsedSkillItemID") == true and type(locked_id) == "number" and locked_id > 0) then
        locked_id = json.null
    else
        locked_id = math.floor(locked_id)
    end

    local is_lose, shop_searches, shop_total, shop_scanned = false, 0, json.null, {}
    if effective_phase == "SoulShop" then
        is_lose, shop_searches, shop_total, shop_scanned = read_shop_state(soul_sub, search_sub)
    end

    local active_totals_obj = is_valid_uobj(soul_sub) and safe_get(soul_sub, "ActiveRoundTotals") or nil
    local next_draw_soul_id = json.null
    local next_draw_cnt = 0
    if is_valid_uobj(soul_sub) then
        local pending_souls = safe_get(soul_sub, "PendingNextRoundSoulIDs")
        foreach_tarray(pending_souls, function(_, sname)
            local ss = safe_fname_str(sname)
            if ss then
                next_draw_soul_id = ss
                next_draw_cnt = 1
            end
        end)
    end

    local free_changes_left = 0
    pcall(function()
        if main_sub.GetRemainingFreeChangeCount then
            free_changes_left = main_sub:GetRemainingFreeChangeCount() or 0
        elseif main_sub.FreeChangeRemainingCount ~= nil then
            free_changes_left = main_sub.FreeChangeRemainingCount
        end
    end)

    local drinks_drunk = 0
    foreach_tarray(safe_get(main_sub, "PlayerDrinksPlayedThisRound"), function()
        drinks_drunk = drinks_drunk + 1
    end)

    return {
        seq = tracker.seq,
        phase = effective_phase,
        board_gen = tracker.board_gen,
        round = round,
        turn_in_round = math.max(0, safe_get(main_sub, "CurrentTurn") or 0),
        player_level = math.max(1, math.min(20, safe_get(prog_sub, "CurrentPlayerLevel") or 1)),
        total_battle_xp = math.max(0, safe_get(prog_sub, "CurrentTotalXP") or 0),
        run_alcohol_consumed = math.max(0, safe_get(prog_sub, "CurrentRunAlcoholConsumed") or 0),
        player_alcohol = math.floor(p_alc),
        player_alcohol_max = math.floor(p_alc_max),
        persistent_alcohol_max_bonus = math.floor(safe_get(prog_sub, "PersistentAlcoholMaxBonus") or 0),
        fam_alcohol = math.floor(f_alc),
        fam_alcohol_max = f_alc_max and math.floor(f_alc_max) or json.null,
        lp = math.floor(lp),
        max_lp = math.floor(max_lp),
        total_busts = total_busts,
        coins = math.max(0, math.floor(safe_get(prog_sub, "CurrentCoins") or 0)),
        hand_limit = hand_limit,
        fam_rule_gauge = math.max(0, math.floor(safe_get(main_sub, "FamRuleGauge") or 0)),
        reroll_count = tracker.reroll_count,
        free_changes_left = math.max(0, math.floor(free_changes_left)),
        player_drinks_drunk_round = drinks_drunk,
        cool_off_uses = 0,
        double_fist_remaining = 0,
        double_fist_proc_pct = 0,
        first_player_pick = first_player_pick,
        bell_of_confusion_active = false,
        bell_proc_pct = 0,
        skip_player_pick = false,
        pukey_kiss_active = false,
        pukey_kiss_keep_checks = 0,
        pending_draw_checks = 0,
        pending_doping_livers = { 0, 0, 0, 0 },
        locked_trick_skill_id = locked_id,
        req_alcohol_addition = math.floor(safe_get(rest, "RequiredAlcoholAddition") or 0),
        trick_coin_cost = math.floor(safe_get(rest, "TrickUseCoinCost") or 0),
        fam_triple_forced_next = false,
        fam_change_count = tracker.fam_change_count,
        unlocked_drink_ids = unlocked_drinks,
        skill_ranks = skill_ranks,
        owned_unique_soul_ids = owned_souls,
        active_fam_rule_ids = active_fam,
        pending_fam_rule_ids = pending_fam,
        hand = hand,
        dealt_drink_ids = dealt_ids,
        glasses = glasses,
        shop_is_lose = is_lose,
        shop_searches_left = shop_searches,
        shop_total_offers = shop_total,
        shop_scanned_soul_ids = shop_scanned,
        force_shop_advise = tracker.shop_force_advise,
        passive_totals = passive_totals_obj and build_round_modifiers(passive_totals_obj) or json.null,
        round_mods = build_round_modifiers(active_totals_obj),
        next_round_mods = build_round_modifiers(nil),
        next_round_draw_soul_id = next_draw_soul_id,
        next_round_draw_count = next_draw_cnt,
    }
end

local function write_state_if_changed()
    local snap = build_live_snapshot()
    if not snap then
        return
    end
    -- Compare without seq first to avoid bumping seq when nothing changed.
    snap.seq = 0
    local body_key = json.encode(snap)
    if body_key == tracker.last_state_json then
        return
    end
    tracker.last_state_json = body_key
    tracker.seq = tracker.seq + 1
    snap.seq = tracker.seq
    local encoded = json.encode(snap)

    local ok, err = pcall(function()
        local f = assert(io.open(STATE_TMP_PATH, "wb"))
        f:write(encoded)
        f:close()
        os.remove(STATE_PATH)
        assert(os.rename(STATE_TMP_PATH, STATE_PATH))
    end)
    if not ok then
        log_diag("write state.json failed: " .. tostring(err))
    end
end

local function poll_advice_file()
    pcall(function()
        local f = io.open(ADVICE_PATH, "rb")
        if not f then
            return
        end
        local raw = f:read("*a")
        f:close()
        if raw and raw ~= "" and raw ~= tracker.advice_mtime_tag then
            local decoded = json.decode(raw)
            if type(decoded) == "table" and decoded.status then
                tracker.cached_advice = decoded
                tracker.advice_mtime_tag = raw
            end
        end
    end)
end

-- Periodic sync: install late-loaded Blueprint hooks, ensure HUD enabled, sync state & advice.
local function tick_sync()
    install_gameplay_hooks()
    pcall(function()
        if UEHelpers and UEHelpers.GetPlayerController then
            local pc = UEHelpers.GetPlayerController()
            if is_valid_uobj(pc) then
                local hud = safe_get(pc, "MyHUD")
                if is_valid_uobj(hud) and safe_get(hud, "bShowHUD") == false then
                    hud.bShowHUD = true
                end
            end
        end
    end)
    write_state_if_changed()
    poll_advice_file()
end

if LoopInGameThreadWithDelay then
    LoopInGameThreadWithDelay(120, function()
        tick_sync()
        return false
    end)
else
    LoopAsync(120, function()
        ExecuteInGameThread(tick_sync)
        return false
    end)
end

-- Broadcast-ready in-engine HUD renderer (AHUD:ReceiveDrawHUD).
local COL_BG       = { R = 0.05, G = 0.06, B = 0.09, A = 0.84 }
local COL_HEADER   = { R = 0.10, G = 0.14, B = 0.22, A = 0.92 }
local COL_BAR_BG   = { R = 0.14, G = 0.16, B = 0.22, A = 0.90 }
local COL_WHITE    = { R = 0.95, G = 0.97, B = 1.00, A = 1.00 }
local COL_MUTED    = { R = 0.68, G = 0.74, B = 0.82, A = 1.00 }
local COL_GREEN    = { R = 0.30, G = 0.92, B = 0.55, A = 1.00 }
local COL_GOLD     = { R = 1.00, G = 0.82, B = 0.25, A = 1.00 }
local COL_RED      = { R = 1.00, G = 0.36, B = 0.36, A = 1.00 }
local COL_CYAN     = { R = 0.35, G = 0.88, B = 1.00, A = 1.00 }

local function draw_rect(hud, x, y, w, h, col)
    hud:DrawRect(col, x, y, w, h)
end

local function draw_text(hud, text, x, y, col, scale)
    hud:DrawText(tostring(text), col, x, y, nil, scale or 1.05, false)
end

RegisterHook("/Script/Engine.HUD:ReceiveDrawHUD", function(ctx, size_x, size_y)
    if not tracker.enabled_hud then
        return
    end
    local adv = tracker.cached_advice
    if not adv then
        return
    end

    local ok, err = pcall(function()
        local hud = ctx:get()
        if not is_valid_uobj(hud) then
            return
        end
        local sw = 1920
        pcall(function() sw = size_x:get() end)
        local panel_w = 450.0
        local x0 = math.max(16.0, sw - panel_w - 22.0)
        local y0 = 20.0

        local recs = adv.recommendations or {}
        local slots = adv.slots or {}
        local shop = adv.shop
        local row_h = 20.0
        local total_h = 112.0 + (#recs > 0 and (26.0 + math.min(3, #recs) * row_h) or 28.0)
        if #slots > 0 then
            total_h = total_h + 24.0 + #slots * row_h
        end
        if shop then
            local offers = shop.offers or {}
            total_h = total_h + 28.0 + #offers * row_h
        end

        draw_rect(hud, x0, y0, panel_w, total_h, COL_BG)
        draw_rect(hud, x0, y0, panel_w, 28.0, COL_HEADER)

        local hdr = string.format(
            "PUKEY AI v8  |  R%d  %s  (%.1fms)",
            adv.round or 0,
            adv.phase or "",
            adv.search_ms or 0.0
        )
        draw_text(hud, hdr, x0 + 10.0, y0 + 5.0, COL_CYAN, 1.05)

        local y = y0 + 34.0
        local ev = adv.eval
        if ev then
            local eval_line = string.format(
                "Rnd %.1f%%   Rem %.1fR   R99 %.1f%%   ND %.1f%%",
                (ev.v_round or 0.0) * 100.0,
                ev.v_rounds or 0.0,
                (ev.p_clear or 0.0) * 100.0,
                (ev.p_nd or 0.0) * 100.0
            )
            draw_text(hud, eval_line, x0 + 10.0, y, COL_WHITE, 1.0)
            y = y + 20.0

            -- R99 Clear Probability Bar
            local bar_w = panel_w - 20.0
            local fill = math.max(0.0, math.min(1.0, ev.p_clear or 0.0))
            draw_rect(hud, x0 + 10.0, y, bar_w, 7.0, COL_BAR_BG)
            local bar_col = (fill >= 0.70 and COL_GREEN) or (fill >= 0.35 and COL_GOLD) or COL_RED
            if fill > 0.005 then
                draw_rect(hud, x0 + 10.0, y, bar_w * fill, 7.0, bar_col)
            end
            y = y + 14.0
        else
            y = y + 4.0
        end

        -- Headline / Best Action
        local best = adv.best_action
        if adv.status == "ok" and best then
            draw_text(hud, ">> " .. (best.label or adv.message or ""), x0 + 10.0, y, COL_GOLD, 1.2)
            y = y + 26.0
            for i = 1, math.min(3, #recs) do
                local r = recs[i]
                local c = (i == 1) and COL_GREEN or COL_MUTED
                local line = string.format(
                    "%d) %-24s  R99 %5.1f%%  ND %4.1f%%  (%+.1f%%)",
                    i,
                    (r.label or ""):sub(1, 24),
                    (r.p_clear or 0.0) * 100.0,
                    (r.p_nd or 0.0) * 100.0,
                    (r.delta_p_clear or 0.0) * 100.0
                )
                draw_text(hud, line, x0 + 12.0, y, c, 0.95)
                y = y + row_h
            end
        else
            local st_col = (adv.status == "error") and COL_RED or COL_GOLD
            draw_text(hud, adv.message or adv.status or "Waiting...", x0 + 10.0, y, st_col, 1.05)
            y = y + 26.0
        end

        -- Glass Slot Belief Table
        if #slots > 0 then
            y = y + 4.0
            draw_text(hud, "Glasses Belief:", x0 + 10.0, y, COL_CYAN, 0.95)
            y = y + 18.0
            for _, sl in ipairs(slots) do
                local tag = (not sl.intact and "GONE") or (sl.opened and "OPEN") or "HIDN"
                local drinks_s = {}
                for _, d in ipairs(sl.top_drinks or {}) do
                    if #drinks_s < 2 then
                        drinks_s[#drinks_s + 1] = string.format(
                            "%s %.0f%%",
                            (d.name or ""):sub(1, 8),
                            (d.prob or 0.0) * 100.0
                        )
                    end
                end
                local col = COL_WHITE
                if not sl.intact then
                    col = COL_MUTED
                elseif (sl.p_player_bust or 0.0) > 0.25 then
                    col = COL_RED
                elseif sl.certain and (sl.p_player_bust or 0.0) < 0.01 then
                    col = COL_GREEN
                end
                local line = string.format(
                    "G%d [%s] E:%+4.1f B:%3.0f%%  %s",
                    (sl.slot or 0) + 1,
                    tag,
                    sl.expected_alc or 0.0,
                    (sl.p_player_bust or 0.0) * 100.0,
                    table.concat(drinks_s, "/")
                )
                draw_text(hud, line, x0 + 12.0, y, col, 0.92)
                y = y + row_h
            end
        end

        -- Soul Shop Table
        if shop then
            y = y + 4.0
            draw_text(hud, shop.headline or "Soul Shop", x0 + 10.0, y, COL_GOLD, 1.0)
            y = y + 20.0
            for _, off in ipairs(shop.offers or {}) do
                local mark = off.buy_recommended and "[BUY] " or "[skip]"
                local col = off.buy_recommended and COL_GREEN or COL_MUTED
                local line = string.format(
                    "%s %s (%dc)",
                    mark,
                    (off.name or off.soul_id or ""):sub(1, 28),
                    off.cost or 0
                )
                draw_text(hud, line, x0 + 12.0, y, col, 0.94)
                y = y + row_h
            end
        end

        draw_text(hud, "[F8] HUD  [F7] Force Shop  [F9] Diag", x0 + 10.0, y0 + total_h - 19.0, COL_MUTED, 0.85)
    end)

    if not ok and not tracker.hud_draw_err_logged then
        tracker.hud_draw_err_logged = true
        log_diag("ReceiveDrawHUD error: " .. tostring(err))
    end
end)

-- Hotkeys: F8 toggle HUD, F7 force SoulShop advise, F9 write reflection diagnostics.
pcall(function()
    if not RegisterKeyBind or not Key then
        return
    end
    RegisterKeyBind(Key.F8, function()
        tracker.enabled_hud = not tracker.enabled_hud
        print("[PukeyHelper] HUD " .. (tracker.enabled_hud and "ON" or "OFF"))
    end)

    RegisterKeyBind(Key.F7, function()
        ExecuteInGameThread(function()
            tracker.shop_force_advise = true
            tracker.last_state_json = nil
            write_state_if_changed()
            print("[PukeyHelper] Forced partial Soul Shop evaluation")
        end)
    end)

    RegisterKeyBind(Key.F9, function()
        ExecuteInGameThread(function()
            tracker.hud_draw_err_logged = false
            local main_sub = find_subsystem("BCS_MainGameSubsystem")
            local prog_sub = find_subsystem("BCS_PlayerProgressSubsystem")
            local soul_sub = find_subsystem("BCS_SoulSubsystem")
            local search_sub = find_subsystem("BCS_SearchModeSubsystem")
            log_diag(string.format(
                "F9 diag: phase=%s board_gen=%d shuffled=%s main=%s prog=%s soul=%s search=%s",
                tostring(tracker.phase),
                tracker.board_gen,
                tostring(tracker.is_shuffled),
                tostring(is_valid_uobj(main_sub)),
                tostring(is_valid_uobj(prog_sub)),
                tostring(is_valid_uobj(soul_sub)),
                tostring(is_valid_uobj(search_sub))
            ))
            local snap = build_live_snapshot()
            if snap then
                log_diag("Live snapshot: " .. json.encode(snap))
            end
            print("[PukeyHelper] Wrote diagnostics to " .. DIAG_PATH)
        end)
    end)
end)
