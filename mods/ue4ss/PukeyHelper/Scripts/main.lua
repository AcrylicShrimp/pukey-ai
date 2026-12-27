-- PUKEY GODDESS SHOT TRICK (99-Round Challenge Mode) Fair-Play AI Helper
-- RE-UE4SS Lua mod:
--   1. Starts the pure-Rust advisor + native Win32 layered overlay in `pukey_helper.dll`
--      via `package.loadlib` (zero Lua C API calls).
--   2. Reads public UE5.8 subsystems & GameplayAbilities with strict Fair-Play guards
--      (never inspects post-shuffle hidden glasses or uninspected Soul Shop spots).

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
local MOD_ROOT = SCRIPTS_DIR:gsub("[Ss][Cc][Rr][Ii][Pp][Tt][Ss]/$", "")
local RUNTIME_DIR = MOD_ROOT .. "runtime/"
local TRACE_PATH = RUNTIME_DIR .. "trace.jsonl"
local TRACE_MAX_BYTES = 10 * 1024 * 1024
local STATE_PATH = RUNTIME_DIR .. "state.json"
local STATE_TMP_PATH = RUNTIME_DIR .. "state.tmp"
local SCREEN_PATH = RUNTIME_DIR .. "screen.json"
local SCREEN_REQ_PATH = RUNTIME_DIR .. "screen_req.json"
local SCREEN_REQ_TMP_PATH = RUNTIME_DIR .. "screen_req.tmp"
local ADVICE_PATH = RUNTIME_DIR .. "advice.json"
local RESOLVE_DIAG_PATH = RUNTIME_DIR .. "resolve_diag.json"
local DIAG_PATH = RUNTIME_DIR .. "lua_diag.log"
local DIAG_FALLBACK_PATH = MOD_ROOT .. "lua_diag.log"

local json = dofile(SCRIPTS_DIR .. "json.lua")
local unpack_fn = table.unpack or unpack

local function log_diag(msg)
    pcall(function()
        local f = io.open(DIAG_PATH, "a") or io.open(DIAG_FALLBACK_PATH, "a")
        if f then
            f:write(string.format("[%s] %s\n", os.date("%H:%M:%S"), tostring(msg)))
            f:close()
        end
    end)
end

local function finite(v)
    return type(v) == "number" and v == v and math.abs(v) < 1e7
end

local function valid_ptr_addr(v)
    if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge then
        return false
    end
    if math.type and math.type(v) == "integer" then
        return v >= 0x10000
    end
    return v >= 0x10000 and v <= 9007199254740992 and math.floor(v) == v
end

-- Runtime state tracked strictly from player-observable events.
local tracker = {
    overlay_mode = "full",
    dll_ok = false,
    dll_err = nil,
    seq = 0,
    phase = "Idle",
    board_gen = 0,
    board_pouring = false,
    is_shuffled = false,
    pre_shuffle_drinks = nil, -- sorted multiset {id1, id2, id3} captured before shuffle
    reroll_in_progress_round = nil,
    reroll_in_progress_turn = nil,
    board_ability = nil,
    board_ability_turn = -1,
    overridden_slots = {},        -- [slot0_based] = true when directly matched by BP:HoH:ChangeDrink
    hoh_cast_pending = false,     -- true from NotifyTrickUsed(8) until BP:HoH:ChangeDrink or trick cancel
    hoh_board_unattributed = false, -- true when any HoH cast on this board could not be deterministically attributed
    turn_rerolls_used = 0,
    last_turn = -1,
    last_dealt_round = 0,
    last_dealt_turn = -1,
    fam_change_count = 0,
    fam_suggest_turn = -1,
    hook_events = {},
    last_written_phase = "Idle",
    pending_doping_casts = { 0, 0, 0, 0 },
    double_fist_remaining = 0,
    bell_of_confusion_active = false,
    skip_player_pick = false,
    pukey_kiss_active = false,
    pending_trick_id = nil,
    pending_trick_card = nil,
    last_used_trick_id = nil,
    pending_cancel_card = nil,
    pending_trick_prev_val = nil,
    cancel_window_was_open = false,
    shop_is_lose = false,
    trip_death_pending = false,
    trip_death_known = false,
    fam_gauge_total = 0,
    fam_gauge_synced = false,
    fam_suggest_gauge_pending = false,
    shop_saw_assignments = false,
    shop_assignments_ready = false,
    shop_force_advise = false,
    shop_slot_order = {},       -- preserves stable slot order 1..3 by InteractPointID
    shop_scanned_by_point = {}, -- [point_id] = soul_id (only after player interaction)
    shop_bought_by_point = {},  -- [point_id] = true once cleared from SearchAssignments
    last_round = 0,
    last_state_json = nil,
    last_screen_req_body = nil,
    screen_req_seq = 0,
    write_fail_streak = 0,
    hooks_installed = {},
    hook_results = {},
    notify_hook_ok = false,
    subsystems = {},
}

-- Load and start the pure-Rust advisor + native Win32 overlay thread cleanly.
-- LoadLibraryExA(..., LOAD_WITH_ALTERED_SEARCH_PATH) requires backslashes on Windows.
local resolve_widgets_fn = nil
do
    local ok, err = pcall(function()
        local dll_path = (SCRIPTS_DIR .. "pukey_helper.dll"):gsub("/", "\\")
        local init_fn, load_err = package.loadlib(dll_path, "pukey_start")
        if type(init_fn) ~= "function" then
            error("package.loadlib failed for pukey_start in " .. dll_path .. ": " .. tostring(load_err))
        end
        local rw_fn, rw_err = package.loadlib(dll_path, "pukey_resolve_widgets")
        if type(rw_fn) ~= "function" then
            error("package.loadlib failed for pukey_resolve_widgets in " .. dll_path .. ": " .. tostring(rw_err))
        end
        init_fn()
        resolve_widgets_fn = rw_fn
    end)
    tracker.dll_ok = ok
    tracker.dll_err = ok and nil or tostring(err)
    if not ok then
        log_diag("DLL load error: " .. tostring(err))
        print("[PukeyHelper] ERROR loading pukey_helper.dll: " .. tostring(err))
    else
        print("[PukeyHelper] Loaded pukey_helper.dll advisor + Win32 overlay")
    end
end

local function is_valid_uobj(obj)
    if not obj then
        return false
    end
    local ok, res = pcall(function()
        return obj.IsValid ~= nil and obj:IsValid() == true
    end)
    return ok and res == true
end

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

-- In RE-UE4SS, reflected UFunctions are callable full userdata (`type == "userdata"`),
-- so check `fn == nil` rather than `type(fn) ~= "function"`.
local function safe_call(obj, method, ...)
    if not is_valid_uobj(obj) then
        return nil, false
    end
    local n_args = select("#", ...)
    local args = { ... }
    local ok, res = pcall(function()
        local fn = obj[method]
        if fn == nil then
            error("missing method: " .. tostring(method))
        end
        return fn(obj, unpack_fn(args, 1, n_args))
    end)
    if ok then
        return res, true
    end
    return nil, false
end

local function widget_is_visible(w)
    return is_valid_uobj(w) and safe_call(w, "IsVisible") == true
end

local function widget_is_attached_to_screen(w, depth)
    if not widget_is_visible(w) then
        return false
    end
    depth = depth or 0
    if depth > 16 then
        return false
    end
    local in_vp, ok_vp = safe_call(w, "IsInViewport")
    if ok_vp and in_vp == true then
        return true
    end
    local parent = safe_call(w, "GetParent")
    if is_valid_uobj(parent) then
        return widget_is_attached_to_screen(parent, depth + 1)
    end
    return not (ok_vp and in_vp == false)
end

local function is_live_run_skill_widget(w)
    if not is_valid_uobj(w) then
        return false
    end
    local name = safe_call(w, "GetFullName")
    return (type(name) ~= "string" or not name:find("Default__", 1, true))
        and widget_is_attached_to_screen(w)
end

local function has_visible_run_skill()
    for _, cls in ipairs({ "BCS_RunSkillWidget", "WB_MainGame_RunSkill_C" }) do
        local enumerated = false
        if FindAllOf then
            local ok, list = pcall(FindAllOf, cls)
            if ok and type(list) == "table" then
                enumerated = true
                for _, w in ipairs(list) do
                    if is_live_run_skill_widget(w) then
                        return true
                    end
                end
            end
        end
        if not enumerated and FindFirstOf then
            local ok, w = pcall(FindFirstOf, cls)
            if ok and is_live_run_skill_widget(w) then
                return true
            end
        end
    end
    return false
end

local FAM_GAUGE_DRINK_HOOK = "/Script/Bacchus.BCS_MainGameSubsystem:OnBartenderDrinkedForFamRuleGauge"
local FAM_GAUGE_RESET_HOOK = "/Script/Bacchus.BCS_MainGameSubsystem:ResetFamRuleGauge"

local function fam_gauge_hooks_ready()
    return tracker.hooks_installed[FAM_GAUGE_DRINK_HOOK] == true
        and tracker.hooks_installed[FAM_GAUGE_RESET_HOOK] == true
end

local function read_fam_gauge_raw(main_sub)
    if not is_valid_uobj(main_sub) then
        return nil, nil
    end
    local raw = safe_get(main_sub, "FamRuleGauge")
    if not finite(raw) or raw < 0 then
        local raw_call, ok_raw = safe_call(main_sub, "GetFamRuleGauge")
        if ok_raw and finite(raw_call) and raw_call >= 0 then
            raw = raw_call
        else
            raw = nil
        end
    end
    local raw_val = raw ~= nil and math.floor(raw) or nil

    local gmax = nil
    local gmax_call, ok_gmax = safe_call(main_sub, "GetFamRuleGaugeMax")
    if ok_gmax and finite(gmax_call) and gmax_call >= 1 then
        gmax = gmax_call
    else
        local gmax_rule = safe_get(safe_get(main_sub, "MainGameRule"), "FamRuleGaugeMax")
        if not finite(gmax_rule) or gmax_rule < 1 then
            gmax_rule = safe_get(safe_get(main_sub, "MainGameRuleDataAsset"), "FamRuleGaugeMax")
        end
        if finite(gmax_rule) and gmax_rule >= 1 then
            gmax = gmax_rule
        end
    end
    local gmax_val = gmax ~= nil and math.floor(gmax) or nil
    return raw_val, gmax_val
end

-- Returns `true` (same address), `false` (confirmed distinct or invalid), or `nil` (validity/address check failed).
local function uobj_identity(a, b)
    if a == nil or b == nil then
        return false
    end
    local ok_va, va = pcall(function()
        return a.IsValid ~= nil and a:IsValid() == true
    end)
    local ok_vb, vb = pcall(function()
        return b.IsValid ~= nil and b:IsValid() == true
    end)
    if not ok_va or not ok_vb then
        return nil
    end
    if not va or not vb then
        return false
    end
    local ok_a, addr_a = pcall(function()
        return a:GetAddress()
    end)
    local ok_b, addr_b = pcall(function()
        return b:GetAddress()
    end)
    if not ok_a or not ok_b or addr_a == nil or addr_b == nil then
        return nil
    end
    return addr_a == addr_b
end

local function same_uobj(a, b)
    return uobj_identity(a, b) == true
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

local function safe_class_name(obj)
    if not is_valid_uobj(obj) then
        return ""
    end
    local ok, name = pcall(function()
        local cls = obj:GetClass()
        if cls and cls.GetFullName then
            return cls:GetFullName()
        elseif cls and cls.GetFName then
            return cls:GetFName():ToString()
        elseif obj.GetFullName then
            return obj:GetFullName()
        end
        return ""
    end)
    if ok and type(name) == "string" then
        return name
    end
    return ""
end

local function foreach_tarray(arr, fn)
    if not arr then
        return false
    end
    local ok = pcall(function()
        if arr.ForEach then
            arr:ForEach(function(idx, elem)
                local val = elem
                local ok_e, e = pcall(function()
                    return elem:get()
                end)
                if ok_e then
                    val = e
                end
                fn(idx, val)
            end)
        elseif type(arr) == "table" then
            for i = 1, #arr do
                fn(i, arr[i])
            end
        else
            error("not iterable")
        end
    end)
    return ok
end

local function foreach_tmap(mp, fn, visible_key)
    if not mp then
        return false
    end
    local ok = pcall(function()
        if mp.ForEach then
            mp:ForEach(function(k, v)
                local kv = k
                local vv = v
                pcall(function()
                    kv = k:get()
                end)
                if visible_key and not visible_key(kv) then
                    fn(kv, nil)
                    return
                end
                pcall(function()
                    vv = v:get()
                end)
                fn(kv, vv)
            end)
        end
    end)
    return ok
end

-- Unordered raw GlassesOnBoard array, used strictly for pre-shuffle multiset capture.
-- Returns (list, ok) so verified empty ({}, true) is distinct from lookup/iteration failure ({}, false).
local function read_glasses_array(main_sub)
    if not is_valid_uobj(main_sub) then
        return {}, false
    end
    local handler = safe_get(main_sub, "GlassPlacementHandler")
    if not is_valid_uobj(handler) then
        return {}, false
    end
    local glasses_arr = safe_get(handler, "GlassesOnBoard")
    if glasses_arr == nil then
        return {}, false
    end
    local list = {}
    local all_valid = true
    local ok = foreach_tarray(glasses_arr, function(_, g)
        if is_valid_uobj(g) then
            list[#list + 1] = g
        else
            all_valid = false
        end
    end)
    if not ok or not all_valid then
        return {}, false
    end
    return list, true
end

-- Canonical visual Left/Center/Right glass slots (1..3), stable even after Breakthrough smashes one.
local function read_visual_glasses(main_sub)
    local handler = safe_get(main_sub, "GlassPlacementHandler")
    if not is_valid_uobj(handler) then
        return { nil, nil, nil }
    end
    local gl = safe_call(handler, "GetGlassLeft")
    local gc = safe_call(handler, "GetGlassCenter")
    local gr = safe_call(handler, "GetGlassRight")
    return {
        is_valid_uobj(gl) and gl or nil,
        is_valid_uobj(gc) and gc or nil,
        is_valid_uobj(gr) and gr or nil,
    }
end

-- Read UE5's 0-based CurrentTurn as 1-indexed turn_in_round matching pukey-sim.
local function read_turn_in_round(main_sub)
    local fallback = (tracker.last_turn >= 1) and tracker.last_turn or 1
    if not is_valid_uobj(main_sub) then
        return fallback, false
    end
    local raw = safe_get(main_sub, "CurrentTurn")
    if not finite(raw) then
        return fallback, false
    end
    return math.max(0, math.floor(raw)) + 1, true
end

-- Read the 3 face-up dealt bottle IDs shown during BoardReroll; only called pre-pour / pre-shuffle.
local function read_drink_deck_ids(main_sub)
    local deck_arr = safe_get(main_sub, "DrinkDeck")
    local ids = {}
    local valid = true
    local ok = foreach_tarray(deck_arr, function(_, asset)
        if not is_valid_uobj(asset) then
            valid = false
            return
        end
        local d_id = safe_get(asset, "DrinkID")
        if type(d_id) ~= "number" or d_id <= 0 then
            valid = false
            return
        end
        ids[#ids + 1] = math.floor(d_id)
    end)
    if not ok or not valid or #ids ~= 3 then
        return nil
    end
    table.sort(ids)
    return ids
end

local function store_pre_shuffle_drinks(ids)
    local prev = tracker.pre_shuffle_drinks
    if prev and (prev[1] ~= ids[1] or prev[2] ~= ids[2] or prev[3] ~= ids[3]) then
        tracker.board_gen = tracker.board_gen + 1
    end
    tracker.pre_shuffle_drinks = ids
end

-- Fair-Play pre-shuffle capture: reads DrinkDeck in SetupDrinkDeck/pre-pour BoardReroll
-- only when GlassesOnBoard is verified empty and pouring has not started, or falls back to
-- GlassesOnBoard only when all 3 poured glasses are visibly open and unselected.
local function capture_pre_shuffle_drinks(main_sub, allow_deck_read)
    if tracker.is_shuffled or not is_valid_uobj(main_sub) then
        return
    end
    local glasses, glasses_ok = read_glasses_array(main_sub)
    if glasses_ok and #glasses > 0 then
        tracker.board_pouring = true
    end
    if allow_deck_read
        and not tracker.board_pouring
        and tracker.phase == "BoardReroll"
        and glasses_ok
        and #glasses == 0
    then
        local deck_ids = read_drink_deck_ids(main_sub)
        if deck_ids then
            store_pre_shuffle_drinks(deck_ids)
            return
        end
    end
    if not glasses_ok or #glasses ~= 3 then
        return
    end
    local ids = {}
    for i = 1, 3 do
        if safe_get(glasses[i], "bIsOpenedToPlayer") ~= true
            or is_valid_uobj(safe_get(glasses[i], "SelectedBy"))
        then
            return
        end
        local d_id = safe_get(safe_get(glasses[i], "DrinkData"), "DrinkID")
        if type(d_id) ~= "number" or d_id <= 0 then
            return
        end
        ids[i] = math.floor(d_id)
    end
    table.sort(ids)
    store_pre_shuffle_drinks(ids)
end

local function read_win_count(prog_sub)
    if not is_valid_uobj(prog_sub) then
        return 0
    end
    return math.max(0, math.floor(safe_get(prog_sub, "CurrentLevelWinCount") or 0))
end

local function record_hook_event(tag)
    if #tracker.hook_events == 32 then
        table.remove(tracker.hook_events, 1)
    end
    table.insert(tracker.hook_events, tag)
end

local function drain_hook_events()
    local events = tracker.hook_events
    tracker.hook_events = {}
    return events
end

local function finalize_pending_hoh(attributed)
    if tracker.hoh_cast_pending and not attributed then
        tracker.hoh_board_unattributed = true
    end
    tracker.hoh_cast_pending = false
end

local function clear_turn_trick_flags()
    tracker.pending_doping_casts = { 0, 0, 0, 0 }
    tracker.double_fist_remaining = 0
    tracker.bell_of_confusion_active = false
    tracker.skip_player_pick = false
    tracker.pukey_kiss_active = false
    finalize_pending_hoh(false)
    tracker.last_used_trick_id = nil
    tracker.pending_cancel_card = nil
    tracker.pending_trick_prev_val = nil
    tracker.cancel_window_was_open = false
end

local function reset_board_state(bump_gen)
    if bump_gen then
        tracker.board_gen = tracker.board_gen + 1
    else
        tracker.board_ability = nil
        tracker.board_ability_turn = -1
    end
    tracker.board_pouring = false
    tracker.reroll_in_progress_round = nil
    tracker.reroll_in_progress_turn = nil
    tracker.is_shuffled = false
    tracker.pre_shuffle_drinks = nil
    tracker.overridden_slots = {}
    tracker.hoh_cast_pending = false
    tracker.hoh_board_unattributed = false
end

local function reset_round_state(is_fresh_run, preserve_board_reroll)
    local prog_sub = find_subsystem("BCS_PlayerProgressSubsystem")
    tracker.last_round = is_fresh_run and 1 or math.max(1, math.min(99, read_win_count(prog_sub) + 1))
    tracker.fam_change_count = 0
    tracker.fam_suggest_turn = -1
    tracker.reroll_in_progress_round = nil
    tracker.reroll_in_progress_turn = nil
    tracker.board_ability = nil
    tracker.board_ability_turn = -1
    tracker.pending_trick_id = nil
    tracker.pending_trick_card = nil
    clear_turn_trick_flags()
    if not (preserve_board_reroll and tracker.phase == "BoardReroll") then
        tracker.turn_rerolls_used = 0
        tracker.last_turn = -1
        tracker.last_dealt_round = 0
        tracker.last_dealt_turn = -1
        tracker.phase = "Resolving"
        reset_board_state(is_fresh_run)
    end
    tracker.shop_is_lose = false
    tracker.trip_death_pending = false
    tracker.trip_death_known = false
    tracker.fam_gauge_total = 0
    tracker.fam_gauge_synced = fam_gauge_hooks_ready()
    tracker.fam_suggest_gauge_pending = false
    if is_fresh_run then
        tracker.shop_saw_assignments = false
        tracker.shop_assignments_ready = false
        tracker.shop_force_advise = false
        tracker.shop_slot_order = {}
        tracker.shop_scanned_by_point = {}
        tracker.shop_bought_by_point = {}
    end
end

-- Returns `true` (confirmed Lose-Shop), `false` (confirmed Win-Shop), or `nil` (lookup failed).
local function resolve_shop_is_lose(search_sub)
    if not is_valid_uobj(search_sub) then
        return nil
    end
    local won_lose, ok_lose = safe_call(search_sub, "IsLoseSearch")
    if ok_lose and type(won_lose) == "boolean" then
        return won_lose
    end
    local won = safe_get(search_sub, "bIsWon")
    if type(won) == "boolean" then
        return not won
    end
    return nil
end

local function on_new_shop_room(is_lose, assignments_ready)
    tracker.phase = "SoulShop"
    if type(is_lose) == "boolean" then
        tracker.shop_is_lose = is_lose
        if is_lose == false then
            tracker.trip_death_pending = false
            tracker.trip_death_known = true
        end
    end
    tracker.fam_gauge_total = 0
    tracker.fam_gauge_synced = fam_gauge_hooks_ready()
    tracker.fam_suggest_gauge_pending = false
    tracker.shop_saw_assignments = false
    tracker.shop_assignments_ready = assignments_ready == true
    tracker.shop_force_advise = false
    tracker.shop_slot_order = {}
    tracker.shop_scanned_by_point = {}
    tracker.shop_bought_by_point = {}
    tracker.last_turn = -1
    tracker.last_dealt_round = 0
    tracker.last_dealt_turn = -1
    tracker.turn_rerolls_used = 0
    tracker.reroll_in_progress_round = nil
    tracker.reroll_in_progress_turn = nil
    tracker.board_ability = nil
    tracker.board_ability_turn = -1
    tracker.fam_change_count = 0
    tracker.fam_suggest_turn = -1
    tracker.pending_trick_id = nil
    tracker.pending_trick_card = nil
    clear_turn_trick_flags()
    reset_board_state(false)
end

-- Returns `true` (confirmed in hand), `false` (confirmed absent), or `nil` (indeterminate).
local function hand_contains_uobj(prog_sub, target_card)
    if not is_valid_uobj(prog_sub) or not is_valid_uobj(target_card) then
        return nil
    end
    local found = false
    local indeterminate = false
    local ok = foreach_tarray(safe_get(prog_sub, "CurrentSkillItems"), function(_, card)
        if not is_valid_uobj(card) then
            indeterminate = true
            return
        end
        local eq = uobj_identity(card, target_card)
        if eq == true then
            found = true
        elseif eq == nil then
            indeterminate = true
        end
    end)
    if found then
        return true
    end
    if not ok or indeterminate then
        return nil
    end
    return false
end

local function revert_canceled_trick(sk_id, prev_val)
    if sk_id == 2 then
        tracker.double_fist_remaining = type(prev_val) == "number" and prev_val or 0
    elseif sk_id == 5 then
        tracker.bell_of_confusion_active = (prev_val == true)
    elseif sk_id == 6 then
        tracker.skip_player_pick = (prev_val == true)
    elseif sk_id == 7 and prev_val then
        local casts = tracker.pending_doping_casts
        casts[prev_val.tier] = math.max(0, casts[prev_val.tier] - 1)
    elseif sk_id == 8 then
        tracker.hoh_cast_pending = false
    elseif sk_id == 9 then
        tracker.pukey_kiss_active = (prev_val == true)
    end
end

local function reconcile_pending_trick_cancel(main_sub, prog_sub)
    if tracker.last_used_trick_id == nil
        or not is_valid_uobj(tracker.pending_cancel_card)
        or not is_valid_uobj(main_sub)
        or not is_valid_uobj(prog_sub)
    then
        return
    end
    if hand_contains_uobj(prog_sub, tracker.pending_cancel_card) ~= true then
        return
    end
    local ok_prop, cancel_item = pcall(function()
        return main_sub.TrickCancelSkillItem
    end)
    if not ok_prop then
        return
    end
    if uobj_identity(cancel_item, tracker.pending_cancel_card) == false then
        revert_canceled_trick(tracker.last_used_trick_id, tracker.pending_trick_prev_val)
        tracker.last_used_trick_id = nil
        tracker.pending_cancel_card = nil
        tracker.pending_trick_prev_val = nil
        tracker.cancel_window_was_open = false
    end
end

local function clear_pending_trick_cancel(main_sub)
    local m = is_valid_uobj(main_sub) and main_sub or find_subsystem("BCS_MainGameSubsystem")
    reconcile_pending_trick_cancel(m, find_subsystem("BCS_PlayerProgressSubsystem"))
    tracker.last_used_trick_id = nil
    tracker.pending_cancel_card = nil
    tracker.pending_trick_prev_val = nil
    tracker.cancel_window_was_open = false
end

-- Only enumerate point keys for availability. Never unwrap a hidden offer.
local function read_search_assignments(soul_sub, inspected)
    local assignments = {}
    foreach_tmap(safe_get(soul_sub, "SearchAssignments"), function(k, v)
        if type(k) == "number" then
            assignments[k] = v and safe_fname_str(v) or true
        end
    end, function(k) return k == inspected end)
    return assignments
end

local function install_native_hook(fn_path, pre_cb, post_cb)
    if tracker.hooks_installed[fn_path] then
        return
    end
    local ok, err = pcall(function()
        if post_cb then
            RegisterHook(fn_path, pre_cb, post_cb)
        else
            RegisterHook(fn_path, pre_cb)
        end
    end)
    tracker.hook_results[fn_path] = ok and "ok" or tostring(err)
    if ok then
        tracker.hooks_installed[fn_path] = true
    else
        log_diag("Native hook failed (" .. fn_path .. "): " .. tostring(err))
    end
end

-- Install all `/Script/Bacchus.*` C++ hooks once at startup (always resident, supports Pre + Post).
local function install_native_hooks()
    install_native_hook(
        "/Script/Bacchus.BCS_MainGameSubsystem:Start",
        function()
            record_hook_event("Start")
            reset_round_state(read_win_count(find_subsystem("BCS_PlayerProgressSubsystem")) == 0)
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_MainGameSubsystem:RestartRoundForDraw",
        function()
            record_hook_event("RestartRoundForDraw")
            reset_round_state(false)
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_MainGameSubsystem:SetupDrinkDeck",
        function(ctx)
            record_hook_event("SetupDrinkDeck")
            local main_sub = nil
            pcall(function() main_sub = ctx:get() end)
            main_sub = is_valid_uobj(main_sub) and main_sub or find_subsystem("BCS_MainGameSubsystem")
            local cur_turn, cur_turn_known = read_turn_in_round(main_sub)
            local prog_sub = find_subsystem("BCS_PlayerProgressSubsystem")
            local cur_round = math.max(1, math.min(99, read_win_count(prog_sub) + 1))
            local reroll_same_round = tracker.reroll_in_progress_round == cur_round
                and (not cur_turn_known
                    or tracker.reroll_in_progress_turn == nil
                    or tracker.reroll_in_progress_turn == cur_turn)
            local resumed_same_turn_reroll = tracker.phase == "Idle" and reroll_same_round
            tracker.reroll_in_progress_round = nil
            tracker.reroll_in_progress_turn = nil
            tracker.fam_suggest_gauge_pending = false
            if resumed_same_turn_reroll then
                tracker.turn_rerolls_used = 1
                tracker.last_dealt_round = cur_round
                if cur_turn_known then
                    tracker.last_turn = cur_turn
                    tracker.last_dealt_turn = cur_turn
                else
                    tracker.last_dealt_turn = -1
                end
                clear_turn_trick_flags()
            elseif cur_round ~= tracker.last_dealt_round
                or (cur_turn_known and tracker.last_dealt_turn >= 1 and cur_turn ~= tracker.last_dealt_turn)
                or (tracker.last_dealt_turn == -1 and not reroll_same_round)
                or (not cur_turn_known and not reroll_same_round)
            then
                tracker.turn_rerolls_used = 0
                tracker.last_dealt_round = cur_round
                if cur_turn_known then
                    tracker.last_turn = cur_turn
                    tracker.last_dealt_turn = cur_turn
                else
                    tracker.last_dealt_turn = -1
                end
                clear_turn_trick_flags()
            else
                tracker.turn_rerolls_used = tracker.turn_rerolls_used + 1
                if cur_turn_known and tracker.last_dealt_turn == -1 then
                    tracker.last_turn = cur_turn
                    tracker.last_dealt_turn = cur_turn
                end
            end
            tracker.phase = "BoardReroll"
            reset_board_state(true)
        end,
        function(ctx)
            local main_sub = nil
            pcall(function() main_sub = ctx:get() end)
            main_sub = is_valid_uobj(main_sub) and main_sub or find_subsystem("BCS_MainGameSubsystem")
            if main_sub
                and not tracker.is_shuffled
                and not tracker.board_pouring
                and tracker.phase == "BoardReroll"
            then
                capture_pre_shuffle_drinks(main_sub, true)
            end
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_MainGameSubsystem:AddGlassToBoard",
        function()
            record_hook_event("AddGlassToBoard")
            tracker.board_pouring = true
        end,
        function(ctx)
            local main_sub = nil
            pcall(function() main_sub = ctx:get() end)
            main_sub = is_valid_uobj(main_sub) and main_sub or find_subsystem("BCS_MainGameSubsystem")
            if main_sub and not tracker.is_shuffled and tracker.phase == "BoardReroll" then
                capture_pre_shuffle_drinks(main_sub, false)
            end
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_GlassPlacementHandler:AddGlassToBoard",
        function()
            record_hook_event("AddGlassToBoard")
            tracker.board_pouring = true
        end,
        function()
            local main_sub = find_subsystem("BCS_MainGameSubsystem")
            if main_sub and not tracker.is_shuffled and tracker.phase == "BoardReroll" then
                capture_pre_shuffle_drinks(main_sub, false)
            end
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_Glass:OpenToPlayer",
        function()
            tracker.board_pouring = true
        end,
        function()
            local main_sub = find_subsystem("BCS_MainGameSubsystem")
            if main_sub and not tracker.is_shuffled and tracker.phase == "BoardReroll" then
                capture_pre_shuffle_drinks(main_sub, false)
            end
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_GlassPlacementHandler:Shuffle",
        function()
            record_hook_event("Shuffle")
            tracker.board_pouring = true
            tracker.reroll_in_progress_round = nil
            tracker.reroll_in_progress_turn = nil
            tracker.board_ability = nil
            tracker.board_ability_turn = -1
            local main_sub = find_subsystem("BCS_MainGameSubsystem")
            if main_sub then
                capture_pre_shuffle_drinks(main_sub, false)
            end
            if tracker.board_gen == 0 then
                tracker.board_gen = 1
            end
            tracker.is_shuffled = true
            tracker.phase = "Resolving"
        end,
        function()
            tracker.board_pouring = true
            tracker.reroll_in_progress_round = nil
            tracker.reroll_in_progress_turn = nil
            tracker.board_ability = nil
            tracker.board_ability_turn = -1
            tracker.is_shuffled = true
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_MainGameSubsystem:SelectRandomFamSkillItem",
        function(ctx)
            record_hook_event("SelectRandomFamSkillItem")
            local main_sub = nil
            pcall(function() main_sub = ctx:get() end)
            main_sub = is_valid_uobj(main_sub) and main_sub or find_subsystem("BCS_MainGameSubsystem")
            local cur_turn = read_turn_in_round(main_sub)
            if tracker.phase ~= "FamRuleSuggest" or cur_turn ~= tracker.fam_suggest_turn then
                tracker.fam_change_count = 0
                tracker.fam_suggest_turn = cur_turn
                tracker.fam_suggest_gauge_pending = true
            end
        end,
        function()
            tracker.phase = "FamRuleSuggest"
        end
    )

    install_native_hook(
        FAM_GAUGE_DRINK_HOOK,
        function(ctx, drinks_param)
            local main_sub = nil
            pcall(function() main_sub = ctx:get() end)
            main_sub = is_valid_uobj(main_sub) and main_sub or find_subsystem("BCS_MainGameSubsystem")
            local count = nil
            pcall(function()
                local arr = drinks_param and drinks_param:get() or nil
                if arr ~= nil then
                    local n = 0
                    local item_bad = false
                    local ok_arr = foreach_tarray(arr, function(_, item)
                        if is_valid_uobj(item) then
                            n = n + 1
                        else
                            item_bad = true
                        end
                    end)
                    if ok_arr and not item_bad then
                        count = n
                    end
                end
            end)
            if count == nil then
                tracker.fam_gauge_synced = false
                return
            end
            if not tracker.fam_gauge_synced then
                return
            end
            if not is_valid_uobj(main_sub) then
                tracker.fam_gauge_synced = false
                return
            end
            local mult = safe_get(main_sub, "FamRuleGaugeMultiplier")
            if not finite(mult) or mult < 1 or mult ~= math.floor(mult) then
                mult = 1
                local fam_bad = false
                local ok_fam = foreach_tarray(safe_get(main_sub, "CurrentFamSkills"), function(_, fa)
                    if not is_valid_uobj(fa) then
                        fam_bad = true
                        return
                    end
                    local fid = safe_get(fa, "SkillItemID")
                    if not finite(fid) or fid < 1 or fid ~= math.floor(fid) then
                        fam_bad = true
                        return
                    end
                    if fid == 2 then
                        mult = 3
                    elseif fid == 1 and mult < 2 then
                        mult = 2
                    end
                end)
                if not ok_fam or fam_bad then
                    tracker.fam_gauge_synced = false
                    return
                end
            end
            tracker.fam_gauge_total = tracker.fam_gauge_total + count * math.floor(mult)
        end
    )

    install_native_hook(
        FAM_GAUGE_RESET_HOOK,
        function() end,
        function(ctx)
            tracker.fam_suggest_gauge_pending = false
            local main_sub = nil
            pcall(function() main_sub = ctx:get() end)
            main_sub = is_valid_uobj(main_sub) and main_sub or find_subsystem("BCS_MainGameSubsystem")
            local raw, gmax = read_fam_gauge_raw(main_sub)
            if raw == nil then
                tracker.fam_gauge_synced = false
            elseif gmax == nil then
                tracker.fam_gauge_total = raw
                tracker.fam_gauge_synced = false
            elseif raw < gmax then
                tracker.fam_gauge_total = raw
                tracker.fam_gauge_synced = fam_gauge_hooks_ready()
            elseif tracker.fam_gauge_synced then
                local next_total = tracker.fam_gauge_total - gmax
                if next_total < raw then
                    tracker.fam_gauge_total = raw
                    tracker.fam_gauge_synced = false
                else
                    tracker.fam_gauge_total = next_total
                end
            else
                tracker.fam_gauge_total = math.max(tracker.fam_gauge_total, raw)
            end
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_MainGameSubsystem:PayFamRuleChangeCost",
        function()
            record_hook_event("PayFamRuleChangeCost")
        end,
        function()
            tracker.fam_change_count = tracker.fam_change_count + 1
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_MainGameSubsystem:NotifyTrickUsed",
        function(ctx, skill_param)
            tracker.pending_trick_id = nil
            tracker.pending_trick_card = nil
            local main_sub = nil
            pcall(function() main_sub = ctx:get() end)
            main_sub = is_valid_uobj(main_sub) and main_sub or find_subsystem("BCS_MainGameSubsystem")
            reconcile_pending_trick_cancel(main_sub, find_subsystem("BCS_PlayerProgressSubsystem"))
            pcall(function()
                local skill_item = skill_param and skill_param:get() or nil
                if not is_valid_uobj(main_sub) or not is_valid_uobj(skill_item) then
                    return
                end
                local can_use, ok_call = safe_call(main_sub, "CanUseTrick", skill_item, {})
                if ok_call and can_use == false then
                    return
                end
                local sk_id = safe_get(skill_item, "SkillItemID")
                if type(sk_id) == "number" and sk_id > 0 then
                    tracker.pending_trick_id = math.floor(sk_id)
                    tracker.pending_trick_card = skill_item
                end
            end)
        end,
        function(ctx)
            local sk_id = tracker.pending_trick_id
            local used_card = tracker.pending_trick_card
            tracker.pending_trick_id = nil
            tracker.pending_trick_card = nil
            if not sk_id then
                return
            end
            local main_sub = nil
            pcall(function() main_sub = ctx:get() end)
            main_sub = is_valid_uobj(main_sub) and main_sub or find_subsystem("BCS_MainGameSubsystem")
            if is_valid_uobj(main_sub) and is_valid_uobj(used_card) then
                local ok_prop, cancel_item = pcall(function()
                    return main_sub.TrickCancelSkillItem
                end)
                if not ok_prop then
                    if sk_id ~= 8 then
                        return
                    end
                else
                    local eq = uobj_identity(cancel_item, used_card)
                    if eq == false then
                        return
                    elseif eq == nil then
                        local cancel_id = safe_get(cancel_item, "SkillItemID")
                        local distinct_id = type(cancel_id) == "number" and math.floor(cancel_id) ~= sk_id
                        if distinct_id or sk_id ~= 8 then
                            return
                        end
                    end
                end
            end
            record_hook_event("NotifyTrickUsed:" .. sk_id)
            tracker.last_used_trick_id = sk_id
            tracker.pending_cancel_card = used_card
            if sk_id == 2 then
                finalize_pending_hoh(false)
                tracker.pending_trick_prev_val = tracker.double_fist_remaining
                tracker.double_fist_remaining = 2
            elseif sk_id == 5 then
                finalize_pending_hoh(false)
                tracker.pending_trick_prev_val = tracker.bell_of_confusion_active
                tracker.bell_of_confusion_active = true
            elseif sk_id == 6 then
                finalize_pending_hoh(false)
                tracker.pending_trick_prev_val = tracker.skip_player_pick
                tracker.skip_player_pick = true
            elseif sk_id == 7 then
                finalize_pending_hoh(false)
                local prog = find_subsystem("BCS_PlayerProgressSubsystem")
                local soul = find_subsystem("BCS_SoulSubsystem")
                local status = safe_get(safe_get(main_sub, "Player"), "DrinkerStatus")
                local alc = safe_get(status, "AlcoholCurrent") or 0
                local restriction = safe_get(main_sub, "TrickUseRestriction")
                local addition = safe_get(restriction, "RequiredAlcoholAddition") or 0
                local totals = safe_get(soul, "ActiveRoundTotals")
                local offset = safe_get(totals, "RequiredAlcoholOffset") or 0
                local tier = 1
                foreach_tmap(safe_get(prog, "SkillItemRanks"), function(k, v)
                    if k == 7 and type(v) == "number" then
                        tier = math.max(1, math.min(4, math.floor(v) + 1))
                    end
                end)
                local thresholds = { 1, 13, 25, 37 }
                while tier > 1 and alc < math.max(0, thresholds[tier] + addition + offset) do
                    tier = tier - 1
                end
                tracker.pending_doping_casts[tier] = tracker.pending_doping_casts[tier] + 1
                tracker.pending_trick_prev_val = { tier = tier }
            elseif sk_id == 8 then
                finalize_pending_hoh(false)
                tracker.pending_trick_prev_val = nil
                tracker.hoh_cast_pending = true
            elseif sk_id == 9 then
                finalize_pending_hoh(false)
                tracker.pending_trick_prev_val = tracker.pukey_kiss_active
                tracker.pukey_kiss_active = true
            else
                finalize_pending_hoh(false)
                tracker.pending_trick_prev_val = nil
            end
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_MainGameSubsystem:CancelCurrentTrickUse",
        function(ctx)
            record_hook_event("CancelTrick")
            local main_sub = nil
            pcall(function() main_sub = ctx:get() end)
            main_sub = is_valid_uobj(main_sub) and main_sub or find_subsystem("BCS_MainGameSubsystem")
            tracker.cancel_window_was_open = is_valid_uobj(main_sub) and is_valid_uobj(safe_get(main_sub, "TrickCancelSkillItem"))
        end,
        function(ctx)
            local was_open = tracker.cancel_window_was_open
            tracker.cancel_window_was_open = false
            local main_sub = nil
            pcall(function() main_sub = ctx:get() end)
            main_sub = is_valid_uobj(main_sub) and main_sub or find_subsystem("BCS_MainGameSubsystem")
            if not was_open or (is_valid_uobj(main_sub) and is_valid_uobj(safe_get(main_sub, "TrickCancelSkillItem"))) then
                return
            end
            if tracker.last_used_trick_id then
                revert_canceled_trick(tracker.last_used_trick_id, tracker.pending_trick_prev_val)
            end
            tracker.last_used_trick_id = nil
            tracker.pending_cancel_card = nil
            tracker.pending_trick_prev_val = nil
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_MainGameSubsystem:CloseTrickCancelWindow",
        function()
            record_hook_event("CloseTrickCancel")
        end,
        function(ctx)
            local main_sub = nil
            pcall(function() main_sub = ctx:get() end)
            main_sub = is_valid_uobj(main_sub) and main_sub or find_subsystem("BCS_MainGameSubsystem")
            if tracker.hoh_cast_pending or tracker.cancel_window_was_open then
                reconcile_pending_trick_cancel(main_sub, find_subsystem("BCS_PlayerProgressSubsystem"))
            else
                clear_pending_trick_cancel(main_sub)
            end
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_MainGameStateAbility:OnTrickUseCanceled",
        function()
            record_hook_event("OnTrickUseCanceled")
            if tracker.last_used_trick_id then
                revert_canceled_trick(tracker.last_used_trick_id, tracker.pending_trick_prev_val)
            end
            tracker.last_used_trick_id = nil
            tracker.pending_cancel_card = nil
            tracker.pending_trick_prev_val = nil
            tracker.cancel_window_was_open = false
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_SearchModeSubsystem:ActivateInteractPointsByWin",
        function()
            record_hook_event("ShopWin")
        end,
        function()
            on_new_shop_room(false, true)
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_SearchModeSubsystem:ActivateInteractPointsByLose",
        function()
            record_hook_event("ShopLose")
        end,
        function()
            on_new_shop_room(true, true)
        end
    )

    install_native_hook(
        "/Script/Bacchus.BCS_InteractObject:Interacted",
        function() end,
        function(ctx)
            pcall(function()
                local obj = ctx:get()
                local pt_id = safe_get(obj, "InteractPointID")
                if type(pt_id) ~= "number" then
                    return
                end
                pt_id = math.floor(pt_id)
                if pt_id <= 0 or tracker.shop_bought_by_point[pt_id] then
                    return
                end
                record_hook_event("Interact:" .. pt_id)
                local soul_sub = find_subsystem("BCS_SoulSubsystem")
                local assignments = read_search_assignments(soul_sub, pt_id)
                local sid = assignments[pt_id]
                if type(sid) == "string" then
                    tracker.shop_scanned_by_point[pt_id] = sid
                end
            end)
        end
    )
end

local function enter_resolving_phase()
    clear_pending_trick_cancel()
    finalize_pending_hoh(false)
    tracker.fam_suggest_gauge_pending = false
    tracker.reroll_in_progress_round = nil
    tracker.reroll_in_progress_turn = nil
    tracker.board_ability = nil
    tracker.board_ability_turn = -1
    if tracker.phase ~= "BoardReroll"
        and tracker.phase ~= "FamRuleSuggest"
        and tracker.phase ~= "SoulShop"
        and tracker.phase ~= "TerminalCleared"
        and tracker.phase ~= "TerminalFailed"
    then
        tracker.phase = "Resolving"
    end
end

-- Blueprint ability hooks: single callback ONLY (RE-UE4SS ignores 3rd arg for /Game/ BPs),
-- installed exclusively on the GameThread via StaticFindObject + lazy retries.
local bp_hook_specs = {
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_Start.GA_MainGameState_Start_C:K2_ActivateAbility",
        cb = function()
            record_hook_event("BP:Start")
            reset_round_state(read_win_count(find_subsystem("BCS_PlayerProgressSubsystem")) == 0, true)
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_PlayDrinkToBoard.GA_MainGameState_PlayDrinkToBoard_C:K2_ActivateAbility",
        cb = function()
            record_hook_event("BP:PlayDrinkToBoard:Activate")
            -- This post-hook runs after Update Reroll Cost has cached the ability.
            tracker.reroll_in_progress_round = nil
            tracker.reroll_in_progress_turn = nil
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_PlayDrinkToBoard.GA_MainGameState_PlayDrinkToBoard_C:Accept",
        cb = function()
            record_hook_event("BP:PlayDrinkToBoard:Accept")
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_PlayDrinkToBoard.GA_MainGameState_PlayDrinkToBoard_C:Reroll",
        cb = function()
            record_hook_event("BP:PlayDrinkToBoard:Reroll")
            local main_sub = find_subsystem("BCS_MainGameSubsystem")
            local prog_sub = find_subsystem("BCS_PlayerProgressSubsystem")
            tracker.reroll_in_progress_round = math.max(1, math.min(99, read_win_count(prog_sub) + 1))
            local r_turn, r_known = read_turn_in_round(main_sub)
            tracker.reroll_in_progress_turn = r_known and r_turn or nil
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_PlayDrinkToBoard.GA_MainGameState_PlayDrinkToBoard_C:Update Reroll Cost",
        cb = function(ctx)
            local ability = nil
            pcall(function() ability = ctx:get() end)
            if is_valid_uobj(ability) then
                tracker.board_ability = ability
                local ab_turn, ab_known = read_turn_in_round(find_subsystem("BCS_MainGameSubsystem"))
                tracker.board_ability_turn = ab_known and ab_turn or -1
                if tracker.phase == "Idle" and not tracker.is_shuffled then
                    -- On reload, the UI confirms the phase but cannot prove the deck is pre-pour.
                    tracker.phase = "BoardReroll"
                    tracker.board_pouring = true
                    local ab_r = safe_get(ability, "RerollCount")
                    if finite(ab_r) and ab_r > 0 then
                        local prog_sub = find_subsystem("BCS_PlayerProgressSubsystem")
                        tracker.turn_rerolls_used = math.floor(ab_r)
                        tracker.last_dealt_round = math.max(1, math.min(99, read_win_count(prog_sub) + 1))
                        if ab_known then
                            tracker.last_dealt_turn = ab_turn
                            tracker.last_turn = ab_turn
                        else
                            tracker.last_dealt_turn = -1
                        end
                    end
                end
            end
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_PlayDrinkToBoard.GA_MainGameState_PlayDrinkToBoard_C:K2_OnEndAbility",
        cb = function()
            record_hook_event("BP:PlayDrinkToBoard:End")
            tracker.reroll_in_progress_round = nil
            tracker.reroll_in_progress_turn = nil
            tracker.board_ability = nil
            tracker.board_ability_turn = -1
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_BustBoth.GA_MainGameState_BustBoth_C:K2_ActivateAbility",
        cb = function()
            record_hook_event("BP:BustBoth")
            tracker.trip_death_pending = false
            reset_round_state(false, true)
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_SelectTrickCard.GA_MainGameState_SelectTrickCard_C:K2_ActivateAbility",
        cb = function()
            record_hook_event("BP:SelectTrickCard")
            if tracker.phase ~= "SelectGlass" then
                tracker.phase = "TrickPhase"
            end
            clear_pending_trick_cancel()
            finalize_pending_hoh(false)
            tracker.board_pouring = true
            tracker.is_shuffled = true
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_SelectGlassPlayer.GA_MainGameState_SelectGlassPlayer_C:K2_ActivateAbility",
        cb = function()
            record_hook_event("BP:SelectGlassPlayer")
            clear_pending_trick_cancel()
            -- In UE5 Ver.1.0.2, casting Heaven or Hell as the last card in hand activates
            -- SelectGlassPlayer before Change Drink fires. Keep hoh_cast_pending=true here so
            -- advice stays safely blocked via hoh_attribution_ambiguous if Change Drink never
            -- arrives; BP:SelectGlassBartender -> enter_resolving_phase() finalizes missed casts.
            tracker.board_pouring = true
            tracker.is_shuffled = true
            tracker.phase = tracker.skip_player_pick and "Resolving" or "SelectGlass"
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_SelectGlassBartender.GA_MainGameState_SelectGlassBartender_C:K2_ActivateAbility",
        cb = function()
            record_hook_event("BP:SelectGlassBartender")
            enter_resolving_phase()
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_Cheer.GA_MainGameState_Cheer_C:K2_ActivateAbility",
        cb = function()
            record_hook_event("BP:Cheer")
            enter_resolving_phase()
            clear_turn_trick_flags()
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_SelectedGlassBoth.GA_MainGameState_SelectedGlassBoth_C:K2_ActivateAbility",
        cb = function()
            record_hook_event("BP:SelectedGlassBoth")
            enter_resolving_phase()
            clear_turn_trick_flags()
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_BustPlayer.GA_MainGameState_BustPlayer_C:K2_ActivateAbility",
        cb = function()
            record_hook_event("BP:BustPlayer")
            local main_sub = find_subsystem("BCS_MainGameSubsystem")
            local player = is_valid_uobj(main_sub) and safe_get(main_sub, "Player") or nil
            local p_status = is_valid_uobj(player) and safe_get(player, "DrinkerStatus") or nil
            local p_alc = safe_get(p_status, "AlcoholCurrent")
            local p_alc_max = safe_get(p_status, "AlcoholMax")
            local rule = is_valid_uobj(main_sub)
                and (safe_get(main_sub, "MainGameRule") or safe_get(main_sub, "MainGameRuleDataAsset"))
                or nil
            local raw_margin = safe_get(rule, "OverkillAlcoholMargin")
            local margin = (type(raw_margin) == "number") and math.max(1, math.floor(raw_margin)) or 10
            tracker.trip_death_pending = (type(p_alc) == "number" and type(p_alc_max) == "number")
                and (p_alc >= p_alc_max + margin)
                or false
            tracker.trip_death_known = (type(p_alc) == "number" and type(p_alc_max) == "number")
            enter_resolving_phase()
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_BustBartender.GA_MainGameState_BustBartender_C:K2_ActivateAbility",
        cb = function()
            record_hook_event("BP:BustBartender")
            tracker.shop_is_lose = false
            tracker.trip_death_pending = false
            tracker.trip_death_known = true
            clear_pending_trick_cancel()
            finalize_pending_hoh(false)
            local prog_sub = find_subsystem("BCS_PlayerProgressSubsystem")
            local win_count = read_win_count(prog_sub)
            local cleared_round = is_valid_uobj(prog_sub) and math.floor(safe_get(prog_sub, "ClearedRound") or 0) or 0
            local cur_round = is_valid_uobj(prog_sub) and math.floor(safe_get(prog_sub, "CurrentRound") or 0) or 0
            local projected_wins = win_count + ((cleared_round < cur_round) and 1 or 0)
            if tracker.phase ~= "SoulShop" and projected_wins >= 99 then
                tracker.phase = "TerminalCleared"
            elseif tracker.phase ~= "SoulShop"
                and tracker.phase ~= "TerminalCleared"
                and tracker.phase ~= "TerminalFailed"
            then
                tracker.phase = "Resolving"
            end
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/State/GA_MainGameState_GameOver.GA_MainGameState_GameOver_C:K2_ActivateAbility",
        cb = function()
            record_hook_event("BP:GameOver")
            tracker.trip_death_pending = false
            tracker.trip_death_known = true
            tracker.phase = "TerminalFailed"
            clear_pending_trick_cancel()
            finalize_pending_hoh(false)
        end,
    },
    {
        fn_path = "/Game/Bacchus/Gameplay/MainGame/SkillItem/Skill/Ability/GA_SkillEffect_SelectGlass_ChangeDrinkByCoinflip.GA_SkillEffect_SelectGlass_ChangeDrinkByCoinflip_C:Change Drink",
        cb = function(ctx)
            record_hook_event("BP:HoH:ChangeDrink")
            local matched_slot0 = nil
            local match_count = 0
            pcall(function()
                local ability = ctx:get()
                local sel_glass = safe_get(ability, "Selected Glass")
                local main_sub = find_subsystem("BCS_MainGameSubsystem")
                if is_valid_uobj(sel_glass) and is_valid_uobj(main_sub) then
                    local glasses = read_visual_glasses(main_sub)
                    for i = 1, 3 do
                        if same_uobj(glasses[i], sel_glass) then
                            matched_slot0 = i - 1
                            match_count = match_count + 1
                        end
                    end
                end
            end)
            if match_count == 1 then
                tracker.overridden_slots[matched_slot0] = true
                finalize_pending_hoh(true)
            else
                tracker.hoh_board_unattributed = true
                tracker.hoh_cast_pending = false
            end
            if tracker.last_used_trick_id == 8 then
                tracker.last_used_trick_id = nil
                tracker.pending_cancel_card = nil
                tracker.pending_trick_prev_val = nil
                tracker.cancel_window_was_open = false
            end
        end,
    },
}

local all_bp_hooks_installed = false
local bp_retry_queued = false

local function try_install_bp_hook(spec)
    if tracker.hooks_installed[spec.fn_path] then
        return
    end
    if StaticFindObject then
        local fn_obj = nil
        pcall(function()
            fn_obj = StaticFindObject(spec.fn_path)
        end)
        if not is_valid_uobj(fn_obj) then
            return
        end
    end
    local ok, err = pcall(function()
        RegisterHook(spec.fn_path, spec.cb)
    end)
    tracker.hook_results[spec.fn_path] = ok and "ok" or tostring(err)
    if ok then
        tracker.hooks_installed[spec.fn_path] = true
    else
        log_diag("BP hook failed (" .. spec.fn_path .. "): " .. tostring(err))
    end
end

local function ensure_bp_hooks_installed()
    if all_bp_hooks_installed then
        return
    end
    local remaining = 0
    for _, spec in ipairs(bp_hook_specs) do
        if not tracker.hooks_installed[spec.fn_path] then
            try_install_bp_hook(spec)
            if not tracker.hooks_installed[spec.fn_path] then
                remaining = remaining + 1
            end
        end
    end
    all_bp_hooks_installed = (remaining == 0)
end

local function install_blueprint_hooks()
    ensure_bp_hooks_installed()
    if NotifyOnNewObject then
        local ok, err = pcall(function()
            NotifyOnNewObject("/Script/GameplayAbilities.GameplayAbility", function()
                if not all_bp_hooks_installed and not bp_retry_queued and ExecuteInGameThread then
                    bp_retry_queued = true
                    ExecuteInGameThread(function()
                        bp_retry_queued = false
                        ensure_bp_hooks_installed()
                    end)
                end
            end)
        end)
        tracker.notify_hook_ok = ok
        if not ok then
            log_diag("NotifyOnNewObject GameplayAbility failed: " .. tostring(err))
        end
    end
end

install_native_hooks()
install_blueprint_hooks()

-- Read Soul Shop interacted offers strictly without peeking uninspected assignments.
local function read_shop_state(soul_sub, search_sub)
    local is_lose = tracker.shop_is_lose
    local searches_left = 0
    local total_offers = json.null
    local current_obj = safe_get(search_sub, "CurrentInteractingObject")
    local assignments = read_search_assignments(soul_sub, safe_get(current_obj, "InteractPointID"))

    if is_valid_uobj(search_sub) then
        local resolved_lose = resolve_shop_is_lose(search_sub)
        if type(resolved_lose) == "boolean" then
            is_lose = resolved_lose
            if tracker.phase == "SoulShop" then
                tracker.shop_is_lose = resolved_lose
                if resolved_lose == false then
                    tracker.trip_death_pending = false
                    tracker.trip_death_known = true
                end
            end
        end
        local rem = safe_get(search_sub, "CurrentCanSearchCount")
        if type(rem) == "number" then
            searches_left = math.max(0, math.floor(rem))
        end

        local active_slots = {}
        local inter_objs = safe_get(search_sub, "InteractObjects")
        foreach_tarray(inter_objs, function(_, obj)
            if is_valid_uobj(obj) then
                local pt_id = safe_get(obj, "InteractPointID")
                if type(pt_id) == "number" then
                    pt_id = math.floor(pt_id)
                end
                if type(pt_id) == "number" and pt_id > 0 and assignments[pt_id] then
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
                    if not tracker.shop_bought_by_point[pt_id] then
                        active_slots[pt_id] = true
                        local interacted = same_uobj(current_obj, obj)
                        if interacted and type(assignments[pt_id]) == "string" then
                            tracker.shop_scanned_by_point[pt_id] = assignments[pt_id]
                        end
                    end
                end
            end
        end)

        local active_cnt = 0
        for _ in pairs(active_slots) do
            active_cnt = active_cnt + 1
        end
        if active_cnt > 0 then
            tracker.shop_saw_assignments = true
            total_offers = math.min(active_cnt, 3)
        elseif tracker.shop_saw_assignments or tracker.shop_assignments_ready then
            total_offers = 0
        end
    end

    local scanned_ids = {}
    for s = 1, 3 do
        local pt = tracker.shop_slot_order[s]
        if pt and tracker.shop_saw_assignments and not assignments[pt] then
            tracker.shop_bought_by_point[pt] = true
            tracker.shop_scanned_by_point[pt] = nil
        end
        if pt and not tracker.shop_bought_by_point[pt] and assignments[pt] and tracker.shop_scanned_by_point[pt] then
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
        alcohol_max_bonus = math.floor(safe_get(totals_struct, "AlcoholMaxBonus") or 0),
        free_change_bonus = math.floor(safe_get(totals_struct, "FreeChangeCountBonus") or 0),
        hand_limit_bonus = math.floor(safe_get(totals_struct, "HandLimitBonus") or 0),
        req_alcohol_offset = math.floor(safe_get(totals_struct, "RequiredAlcoholOffset") or 0),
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

local function build_idle_snapshot()
    return {
        seq = tracker.seq,
        overlay_mode = "off",
        phase = "Idle",
        board_gen = math.floor(tracker.board_gen),
        round = 1,
        player_alcohol = 0,
        player_alcohol_max = 15,
        fam_alcohol = 0,
        lp = 0,
        coins = 0,
        fam_rule_gauge_known = true,
        hoh_attribution_ambiguous = false,
        hoh_board_unattributed = false,
    }
end

local function build_transient_wait_snapshot()
    return {
        seq = tracker.seq,
        overlay_mode = tracker.overlay_mode,
        phase = "Resolving",
        board_gen = math.floor(tracker.board_gen),
        round = math.max(1, math.min(99, math.floor(tracker.last_round > 0 and tracker.last_round or 1))),
        player_alcohol = 0,
        player_alcohol_max = 15,
        fam_alcohol = 0,
        lp = 0,
        coins = 0,
        fam_rule_gauge_known = true,
        hoh_attribution_ambiguous = tracker.hoh_cast_pending or tracker.hoh_board_unattributed,
        hoh_board_unattributed = tracker.hoh_board_unattributed,
    }
end

local function inspect_player_drinker_effects(p_status)
    local pukey_kiss_from_status = false
    local pukey_kiss_keep_checks = 0
    local pending_draw_checks = 0
    if not p_status then
        return pukey_kiss_from_status, pukey_kiss_keep_checks, pending_draw_checks
    end

    foreach_tarray(safe_get(p_status, "DrinkResultEffects"), function(_, eff)
        if is_valid_uobj(eff) then
            local cname = safe_class_name(eff)
            if cname:find("GiveDeltaAlcohol", 1, true) then
                pukey_kiss_from_status = true
            end
        end
    end)

    foreach_tarray(safe_get(p_status, "DrawCardEffects"), function(_, eff)
        if is_valid_uobj(eff) then
            local cname = safe_class_name(eff)
            if cname:find("ReplaceHand", 1, true) then
                local cnt = 0
                foreach_tarray(safe_get(eff, "ReplacementSkillItems"), function()
                    cnt = cnt + 1
                end)
                pukey_kiss_keep_checks = pukey_kiss_keep_checks + cnt
            elseif cname:find("Random", 1, true) then
                foreach_tarray(safe_get(eff, "AdditionalSkillItemDataAssets"), function(_, asset)
                    if is_valid_uobj(asset) then
                        local sk_id = safe_get(asset, "SkillItemID")
                        if type(sk_id) == "number" then
                            sk_id = math.floor(sk_id)
                            if sk_id == 1 then
                                pending_draw_checks = pending_draw_checks + 1
                            end
                        end
                    end
                end)
            end
        end
    end)

    return pukey_kiss_from_status, pukey_kiss_keep_checks, pending_draw_checks
end

local function find_active_board_ability()
    local ok, abilities = pcall(FindAllOf, "GA_MainGameState_PlayDrinkToBoard_C")
    if not ok or type(abilities) ~= "table" then return end
    local fallback, unknown_count = nil, 0
    for _, ab in ipairs(abilities) do
        if is_valid_uobj(ab) then
            local name = safe_call(ab, "GetFullName")
            if type(name) == "string" and not name:find("Default__", 1, true) then
                local active = safe_call(ab, "IsActive")
                if active == true then
                    return ab
                elseif active == nil then
                    unknown_count = unknown_count + 1
                    local cost = safe_get(ab, "RerollCost")
                    if finite(cost) and cost >= 0 then
                        fallback = ab
                    end
                end
            end
        end
    end
    if unknown_count == 1 then
        return fallback
    end
end

local function read_hand_snapshot(prog_sub, hand_widget, is_discard_phase, raw_discard_mode, mode_provided)
    local out = {
        cards = {},
        active = false,
        consistent = true,
        selected_count = 0,
        required_count = 0,
        can_confirm = false,
    }
    local enum_ok = true
    if is_valid_uobj(prog_sub) then
        local ok_arr, arr = pcall(function() return prog_sub.CurrentSkillItems end)
        if not ok_arr or (is_discard_phase and arr == nil) then
            enum_ok = false
        elseif arr ~= nil then
            local ok_enum = foreach_tarray(arr, function(_, card)
                if not is_valid_uobj(card) then
                    enum_ok = false
                    return
                end
                local ok_id, id = pcall(function() return card.SkillItemID end)
                if not ok_id or not finite(id) or id <= 0 then
                    enum_ok = false
                    return
                end
                local auto_rm = safe_get(card, "bAutoRemove") == true
                local rem = auto_rm and (safe_get(card, "AutoRemoveRemainTurn") or -1) or -1
                out.cards[#out.cards + 1] = {
                    slot = #out.cards,
                    uobj = card,
                    addr = safe_call(card, "GetAddress"),
                    skill_id = math.floor(id),
                    remain_turns = math.floor(rem),
                    sealed = safe_get(card, "bIsSealed") == true,
                    selected = false,
                }
            end)
            if not ok_enum then
                enum_ok = false
            end
        end
    elseif is_discard_phase then
        enum_ok = false
    end

    if not is_discard_phase then
        out.consistent = enum_ok
        return out
    end

    local mode_val = nil
    if mode_provided then
        mode_val = raw_discard_mode
    elseif is_valid_uobj(hand_widget) then
        mode_val = safe_get(hand_widget, "bDiscardMode")
    end
    if type(mode_val) ~= "boolean" then
        out.consistent = false
        return out
    end
    if not mode_val then
        out.consistent = enum_ok
        return out
    end

    out.active = true
    local sel = is_valid_uobj(hand_widget) and safe_get(hand_widget, "DiscardSelection") or nil
    if not is_valid_uobj(sel) then
        out.consistent = false
        return out
    end
    local selected, ok_s = safe_call(sel, "GetSelectedCount")
    local required, ok_r = safe_call(sel, "GetRequiredCount")
    local can_confirm, ok_c = safe_call(sel, "CanConfirm")
    local count_known = ok_s and finite(selected) and selected >= 0
    out.selected_count = count_known and math.floor(selected) or 0
    out.required_count = (ok_r and finite(required) and required >= 0) and math.floor(required) or 0
    out.can_confirm = ok_c and can_confirm == true
    local observed, any_err = 0, false
    for i = 1, #out.cards do
        local is_sel, ok_sel = safe_call(sel, "IsSelected", out.cards[i].uobj)
        if not ok_sel or type(is_sel) ~= "boolean" then
            any_err = true
        elseif is_sel then
            out.cards[i].selected = true
            observed = observed + 1
        end
    end
    out.consistent = enum_ok and (not any_err) and ((not count_known) or (observed == out.selected_count))
    return out
end

local function build_live_snapshot()
    local main_sub = find_subsystem("BCS_MainGameSubsystem")
    local prog_sub = find_subsystem("BCS_PlayerProgressSubsystem")
    local soul_sub = find_subsystem("BCS_SoulSubsystem")
    local search_sub = find_subsystem("BCS_SearchModeSubsystem")
    if not is_valid_uobj(prog_sub) then
        if tracker.phase ~= "Idle" then
            return build_transient_wait_snapshot()
        end
        return build_idle_snapshot()
    end

    local is_challenge_res, ok_challenge = safe_call(prog_sub, "IsInChallengeMode")
    local main_res, ok_main = safe_call(main_sub, "IsInGamePhase")
    local search_res, ok_search = safe_call(search_sub, "IsInGamePhase")
    local is_challenge = (ok_challenge and is_challenge_res == true)
    local main_active = (ok_main and main_res == true)
    local search_active = (ok_search and search_res == true)
    local in_event = (is_valid_uobj(main_sub) and safe_get(main_sub, "bIsEventScene") == true)
        or (is_valid_uobj(search_sub) and safe_get(search_sub, "bIsEventScene") == true)

    if not is_challenge or in_event or (not main_active and not search_active) then
        local confirmed_out_of_game = (ok_challenge and is_challenge_res == false)
            or (ok_main and main_res == false and ok_search and search_res == false)
        if confirmed_out_of_game then
            if tracker.phase ~= "Idle" then
                tracker.phase = "Idle"
                reset_board_state(false)
            end
            return build_idle_snapshot()
        end
        if in_event or tracker.phase == "Idle" then
            return build_idle_snapshot()
        end
        return build_transient_wait_snapshot()
    end

    local effective_phase = tracker.phase
    local hand_widget = nil
    local raw_discard_mode = nil
    local discard_mode_read = false
    local discard_state = {
        cards = {},
        active = false,
        consistent = true,
        selected_count = 0,
        required_count = 0,
        can_confirm = false,
    }
    local status_check_open = false
    local run_skill_visible = false
    if search_active then
        if tracker.phase ~= "SoulShop" then
            on_new_shop_room(resolve_shop_is_lose(search_sub), false)
        end
        effective_phase = "SoulShop"
    elseif main_active then
        local status_sub = find_subsystem("BCS_StatusCheckSubsystem")
        status_check_open = is_valid_uobj(status_sub) and (safe_call(status_sub, "IsStatusCheckOpen") == true)
        if effective_phase ~= "TerminalCleared" and effective_phase ~= "TerminalFailed" then
            local avail, ok_avail = safe_call(status_sub, "GetAvailablePhase")
            if avail == 1 and effective_phase ~= "FamRuleSuggest" then
                effective_phase = "TrickPhase"
                tracker.phase = "TrickPhase"
                tracker.board_pouring = true
                tracker.is_shuffled = true
            elseif avail == 2 and effective_phase ~= "FamRuleSuggest" then
                effective_phase = tracker.skip_player_pick and "Resolving" or "SelectGlass"
                tracker.phase = effective_phase
                tracker.board_pouring = true
                tracker.is_shuffled = true
            elseif effective_phase == "Idle" or effective_phase == "SoulShop" then
                effective_phase = "BoardReroll"
            end

            if effective_phase == "TrickPhase" or tracker.phase == "TrickPhase" then
                run_skill_visible = has_visible_run_skill()
            end
            if effective_phase == "TrickPhase" and (
                (ok_avail and avail == 0)
                or status_check_open
                or run_skill_visible
            ) then
                effective_phase = "Resolving"
            elseif effective_phase == "SelectGlass" and status_check_open then
                effective_phase = "Resolving"
            end
        end
        local director = safe_get(main_sub, "MainGameDirector")
        hand_widget = safe_get(director, "HandCardsWidget")
        if is_valid_uobj(hand_widget) then
            raw_discard_mode = safe_get(hand_widget, "bDiscardMode")
        end
        discard_mode_read = true
        local overflow = safe_call(prog_sub, "GetHandOverflowCount") or 0
        if ((raw_discard_mode == true) or (tracker.phase == "Resolving" and type(overflow) == "number" and overflow > 0))
            and effective_phase ~= "TerminalCleared"
            and effective_phase ~= "TerminalFailed"
        then
            clear_turn_trick_flags()
            effective_phase = "DiscardExcess"
        end
    end

    local is_lose, shop_searches, shop_total, shop_scanned = false, 0, json.null, {}
    if effective_phase == "SoulShop" then
        is_lose, shop_searches, shop_total, shop_scanned = read_shop_state(soul_sub, search_sub)
    end
    local in_combat = main_active and effective_phase ~= "SoulShop"

    -- Refresh round tracking via 0..98 CurrentLevelWinCount (Win Shop already incremented win_count).
    local win_count = read_win_count(prog_sub)
    local round = (effective_phase == "SoulShop" and not is_lose)
        and math.max(1, math.min(99, win_count))
        or math.max(1, math.min(99, win_count + 1))
    local turn_in_round, turn_known = 0, false
    if in_combat then
        turn_in_round, turn_known = read_turn_in_round(main_sub)
    end
    if round ~= tracker.last_round then
        tracker.last_round = round
        tracker.fam_change_count = 0
        tracker.fam_suggest_turn = -1
        if not (in_combat and tracker.phase == "BoardReroll") then
            tracker.turn_rerolls_used = 0
            tracker.last_turn = -1
            tracker.last_dealt_round = 0
            tracker.last_dealt_turn = -1
            tracker.reroll_in_progress_round = nil
            tracker.reroll_in_progress_turn = nil
            tracker.board_ability = nil
            tracker.board_ability_turn = -1
        end
    elseif in_combat and turn_known and tracker.last_turn >= 1 and turn_in_round < tracker.last_turn then
        tracker.turn_rerolls_used = 0
        tracker.last_dealt_round = 0
        tracker.last_dealt_turn = -1
        tracker.reroll_in_progress_round = nil
        tracker.reroll_in_progress_turn = nil
        tracker.board_ability = nil
        tracker.board_ability_turn = -1
        tracker.fam_change_count = 0
        tracker.fam_suggest_turn = -1
        tracker.last_turn = turn_in_round
        clear_turn_trick_flags()
    end

    local passive_totals_obj = is_valid_uobj(soul_sub) and safe_get(soul_sub, "CachedPassiveTotals") or nil
    local round_effects_active = is_valid_uobj(soul_sub) and (safe_call(soul_sub, "IsRoundEffectsActive") == true)
    local active_totals_obj = round_effects_active and safe_get(soul_sub, "ActiveRoundTotals") or nil

    local native_hand_limit, ok_hl = safe_call(prog_sub, "GetHandLimit")
    local hand_limit
    if ok_hl and type(native_hand_limit) == "number" and native_hand_limit > 0 then
        hand_limit = math.max(1, math.min(10, math.floor(native_hand_limit)))
    else
        local base_hand_limit = safe_get(prog_sub, "BaseHandLimit") or 2
        local passive_hand_bonus = safe_get(passive_totals_obj, "HandLimitBonus") or 0
        local active_hand_bonus = safe_get(active_totals_obj, "HandLimitBonus") or 0
        hand_limit = math.max(1, math.min(10, math.floor(base_hand_limit + passive_hand_bonus + active_hand_bonus)))
    end

    if in_combat then
        reconcile_pending_trick_cancel(main_sub, prog_sub)
    end
    local hand = {}
    if in_combat or is_lose then
        discard_state = read_hand_snapshot(
            prog_sub,
            hand_widget,
            effective_phase == "DiscardExcess",
            raw_discard_mode,
            discard_mode_read
        )
        for i = 1, #discard_state.cards do
            local c = discard_state.cards[i]
            hand[i] = json.object({
                skill_id = c.skill_id,
                remain_turns = c.remain_turns,
                sealed = c.sealed,
                selected = (effective_phase == "DiscardExcess" and c.selected == true),
            })
        end
    end

    if effective_phase == "BoardReroll" and not tracker.is_shuffled and is_valid_uobj(main_sub) then
        local allow_deck_poll = (tracker.phase == "BoardReroll"
            and not tracker.board_pouring
            and tracker.pre_shuffle_drinks == nil)
        capture_pre_shuffle_drinks(main_sub, allow_deck_poll)
        if tracker.pre_shuffle_drinks ~= nil then
            if tracker.phase == "Idle" then
                tracker.phase = "BoardReroll"
            end
            if tracker.last_dealt_round ~= round or (turn_known and tracker.last_dealt_turn ~= turn_in_round) then
                tracker.last_dealt_round = round
                if turn_known then
                    tracker.last_turn = turn_in_round
                    tracker.last_dealt_turn = turn_in_round
                else
                    tracker.last_dealt_turn = -1
                end
            end
        end
    end

    local player = is_valid_uobj(main_sub) and safe_get(main_sub, "Player") or nil
    local bartender = is_valid_uobj(main_sub) and safe_get(main_sub, "Bartender") or nil
    local p_status = is_valid_uobj(player) and safe_get(player, "DrinkerStatus") or nil
    local b_status = is_valid_uobj(bartender) and safe_get(bartender, "DrinkerStatus") or nil

    local p_alc = safe_get(p_status, "AlcoholCurrent") or 0
    local prog_alc_max, ok_am = safe_call(prog_sub, "GetAlcoholMax")
    local fallback_alc_max = (ok_am and type(prog_alc_max) == "number" and prog_alc_max > 0)
        and prog_alc_max
        or (safe_get(prog_sub, "CurrentAlcoholMax") or 15)
    local p_alc_max = (main_active and not search_active and is_valid_uobj(p_status))
        and (safe_get(p_status, "AlcoholMax") or fallback_alc_max)
        or fallback_alc_max
    local f_alc = safe_get(b_status, "AlcoholCurrent") or 0
    local f_alc_max = safe_get(b_status, "AlcoholMax")

    local lp = safe_get(prog_sub, "CurrentLP") or 0
    local raw_max_lp = safe_get(prog_sub, "CurrentMaxLP")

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

    local has_active_double = false
    local has_active_triple = false
    local active_fam = {}
    if in_combat then
        foreach_tarray(safe_get(main_sub, "CurrentFamSkills"), function(_, fa)
            local fid = safe_get(fa, "SkillItemID")
            if type(fid) == "number" and fid > 0 then
                local fid_int = math.floor(fid)
                active_fam[#active_fam + 1] = fid_int
                if fid_int == 1 then
                    has_active_double = true
                elseif fid_int == 2 then
                    has_active_triple = true
                end
            end
        end)
    end

    local pending_fam = {}
    local pending_fam_base_cost = json.null
    if effective_phase == "FamRuleSuggest" and is_valid_uobj(main_sub) then
        local p1 = safe_get(safe_get(main_sub, "LastSuggestedFamSkill"), "SkillItemID")
        local p2 = safe_get(safe_get(main_sub, "LastSuggestedFamSkillPartner"), "SkillItemID")
        if type(p1) == "number" and p1 > 0 then
            pending_fam[#pending_fam + 1] = math.floor(p1)
        end
        if type(p2) == "number" and p2 > 0 then
            pending_fam[#pending_fam + 1] = math.floor(p2)
        end
        local live_cost, ok_fc = safe_call(main_sub, "GetFamRuleChangeCost")
        if ok_fc and type(live_cost) == "number" and live_cost >= 0 then
            local coin_mult = has_active_triple and 3 or (has_active_double and 2 or 1)
            pending_fam_base_cost = math.floor(live_cost / coin_mult + 0.5)
        end
    end

    -- Glasses: canonical visual Left=1, Center=2, Right=3; strictly Fair-Play (ONLY bIsOpenedToPlayer).
    local visual_glasses = is_valid_uobj(main_sub) and read_visual_glasses(main_sub) or { nil, nil, nil }
    local glasses = {}
    local player_pick_count = 0
    local picked_slot0 = nil
    local hoh_attribution_ambiguous = tracker.hoh_cast_pending or tracker.hoh_board_unattributed
    local board_decision_phase = (effective_phase == "TrickPhase" or effective_phase == "SelectGlass")
    for s = 1, 3 do
        local g = visual_glasses[s]
        if is_valid_uobj(g) then
            local slot0 = s - 1
            local sel_by = safe_get(g, "SelectedBy")
            local is_player_pick = same_uobj(sel_by, player)
            if is_player_pick then
                player_pick_count = player_pick_count + 1
                picked_slot0 = slot0
            end
            local intact = (not is_valid_uobj(sel_by)) or is_player_pick
            local raw_opened = safe_get(g, "bIsOpenedToPlayer")
            local overridden_unreadable = board_decision_phase
                and intact
                and tracker.overridden_slots[slot0]
                and type(raw_opened) ~= "boolean"
            local opened = overridden_unreadable or (raw_opened == true)
            local eff = safe_get(g, "EffectToDrink")
            local mult = math.max(1, math.floor((safe_get(eff, "Multiplier") or 1.0) + 0.5))
            local known_id = json.null
            local ovr_id = json.null
            if opened and not overridden_unreadable and effective_phase ~= "BoardReroll" then
                local d_obj = safe_get(g, "DrinkData")
                local raw_id = safe_get(d_obj, "DrinkID")
                if type(raw_id) == "number" and raw_id > 0 then
                    local d_id = math.floor(raw_id)
                    if tracker.overridden_slots[slot0] then
                        ovr_id = d_id
                    elseif not hoh_attribution_ambiguous then
                        known_id = d_id
                    end
                end
            end
            glasses[s] = json.object({
                intact = intact,
                opened = opened,
                mult = mult,
                known_drink_id = known_id,
                overridden_drink_id = ovr_id,
            })
        else
            local overridden_missing = board_decision_phase and (tracker.overridden_slots[s - 1] == true)
            glasses[s] = json.object({
                intact = overridden_missing,
                opened = overridden_missing,
                mult = 1,
                known_drink_id = json.null,
                overridden_drink_id = json.null,
            })
        end
    end

    if effective_phase == "SelectGlass" and (
        tracker.skip_player_pick
        or (tracker.double_fist_remaining == 0 and player_pick_count >= 1)
        or (tracker.double_fist_remaining > 0 and player_pick_count >= 2)
    ) then
        effective_phase = "Resolving"
    end

    local first_player_pick = json.null
    local double_fist_rem = math.min(2, math.max(0, math.floor(tracker.double_fist_remaining)))
    if tracker.double_fist_remaining > 0 and player_pick_count == 1 and picked_slot0 ~= nil then
        first_player_pick = picked_slot0
        double_fist_rem = 1
    end

    local dealt_ids = { json.null, json.null, json.null }
    if tracker.pre_shuffle_drinks and #tracker.pre_shuffle_drinks == 3 then
        dealt_ids = {
            math.floor(tracker.pre_shuffle_drinks[1]),
            math.floor(tracker.pre_shuffle_drinks[2]),
            math.floor(tracker.pre_shuffle_drinks[3]),
        }
    end

    local rest = is_valid_uobj(main_sub) and safe_get(main_sub, "TrickUseRestriction") or nil
    local locked_id = is_valid_uobj(main_sub) and safe_get(main_sub, "FirstUsedTrickSkillItemID") or nil
    if not (safe_get(rest, "bLockToFirstUsedSkillItemID") == true and type(locked_id) == "number" and locked_id > 0) then
        locked_id = json.null
    else
        locked_id = math.floor(locked_id)
    end

    local pending_next_round_soul_ids = {}
    if is_valid_uobj(soul_sub) then
        foreach_tarray(safe_get(soul_sub, "PendingNextRoundSoulIDs"), function(_, sname)
            local ss = safe_fname_str(sname)
            if ss then
                pending_next_round_soul_ids[#pending_next_round_soul_ids + 1] = ss
            end
        end)
    end

    -- `GetRerollCost` charges `max(0, TurnDelta - FreeChangeCountBonus) * BaseCost`.
    -- Every turn grants 1 base free reroll plus Soul bonuses, and turns with active Fam rules
    -- grant +1 extra free reroll because SuggestChangeRules transitions to PlayDrinkToBoard
    -- via a delayed callback (AbilityScopeLockCount == 0) before K2_OnEndAbility increments CurrentTurn.
    local bonus_free = is_valid_uobj(main_sub)
        and math.max(0, math.floor(safe_call(main_sub, "GetFreeChangeCountPerTurn") or 0))
        or 0
    local total_free = 1 + (#active_fam > 0 and 1 or 0) + bonus_free
    local ui_cost
    if effective_phase == "BoardReroll" and not is_valid_uobj(tracker.board_ability) then
        tracker.board_ability = find_active_board_ability()
        if tracker.board_ability then
            tracker.board_ability_turn = turn_known and turn_in_round or -1
        end
    elseif effective_phase == "BoardReroll" and tracker.board_ability_turn == -1 and turn_known then
        tracker.board_ability_turn = turn_in_round
    end
    -- `RerollCount` is exposed directly on PlayDrinkToBoard ability; reconcile against coherent `ui_cost`.
    if effective_phase == "BoardReroll"
        and is_valid_uobj(tracker.board_ability)
        and (tracker.board_ability_turn == turn_in_round or (not turn_known and tracker.board_ability_turn == -1))
    then
        local ab_rerolls = safe_get(tracker.board_ability, "RerollCount")
        local has_ab_rerolls = finite(ab_rerolls) and ab_rerolls >= 0
        if has_ab_rerolls then
            tracker.turn_rerolls_used = math.floor(ab_rerolls)
            if tracker.pre_shuffle_drinks ~= nil or tracker.turn_rerolls_used > 0 then
                tracker.last_dealt_round = round
                if turn_known then
                    tracker.last_dealt_turn = turn_in_round
                    tracker.last_turn = turn_in_round
                end
            end
        end
        local raw_cost = safe_get(tracker.board_ability, "RerollCost")
        if finite(raw_cost) and raw_cost >= 0 then
            ui_cost = raw_cost
            if ui_cost > 0 then
                local base_step = (round <= 10 and 50 or 60) * (has_active_triple and 3 or (has_active_double and 2 or 1))
                -- Native GetRerollCost = base_step * (paid rerolls already used + 1).
                if base_step > 0 and ui_cost % base_step == 0 then
                    local paid_step = ui_cost / base_step
                    tracker.turn_rerolls_used = math.max(tracker.turn_rerolls_used, total_free + paid_step - 1)
                end
                tracker.last_dealt_round = round
                if turn_known then
                    tracker.last_dealt_turn = turn_in_round
                    tracker.last_turn = turn_in_round
                end
            elseif not has_ab_rerolls then
                tracker.turn_rerolls_used = math.min(tracker.turn_rerolls_used, math.max(0, total_free - 1))
            end
        end
    end
    local free_changes_left = math.max(0, total_free - tracker.turn_rerolls_used)
    local paid_rerolls = math.max(0, tracker.turn_rerolls_used - total_free)

    local trick_coin_cost, ok_cost = safe_call(main_sub, "GetTrickUseCoinCost")
    if not ok_cost or type(trick_coin_cost) ~= "number" then
        trick_coin_cost = safe_get(rest, "TrickUseCoinCost") or 0
    end

    local pk_status, pk_keep_checks, pending_draw_checks = inspect_player_drinker_effects(p_status)
    local challenge_l4 = json.null
    local is_l4, ok_l4 = safe_call(prog_sub, "IsChallengeLevel4Battle")
    if ok_l4 and type(is_l4) == "boolean" then
        challenge_l4 = is_l4
    end

    local emitted_gauge = 0
    local fam_gauge_known = true
    if in_combat then
        local raw_gauge, gauge_max = read_fam_gauge_raw(main_sub)
        if raw_gauge == nil then
            tracker.fam_gauge_synced = false
            emitted_gauge = tracker.fam_gauge_total
            fam_gauge_known = false
        elseif gauge_max == nil then
            local stable_phase = effective_phase ~= "FamRuleSuggest" and effective_phase ~= "Resolving"
            if stable_phase then
                tracker.fam_gauge_total = raw_gauge
            end
            tracker.fam_gauge_synced = false
            emitted_gauge = raw_gauge
            fam_gauge_known = false
        else
            local stable_phase = effective_phase ~= "FamRuleSuggest" and effective_phase ~= "Resolving"
            if stable_phase and raw_gauge < gauge_max then
                tracker.fam_gauge_total = raw_gauge
                tracker.fam_gauge_synced = fam_gauge_hooks_ready()
            elseif stable_phase and tracker.fam_gauge_synced and tracker.fam_gauge_total < raw_gauge then
                tracker.fam_gauge_total = raw_gauge
                tracker.fam_gauge_synced = false
            end
            local base_gauge = tracker.fam_gauge_synced and tracker.fam_gauge_total or math.max(tracker.fam_gauge_total, raw_gauge)
            if effective_phase == "FamRuleSuggest" and tracker.fam_suggest_gauge_pending then
                emitted_gauge = math.max(0, base_gauge - gauge_max)
            else
                emitted_gauge = base_gauge
            end
            fam_gauge_known = tracker.fam_gauge_synced or (stable_phase and raw_gauge < gauge_max)
        end
    end

    local emitted_trip_death = false
    if effective_phase == "SoulShop" and is_lose then
        if tracker.trip_death_known then
            emitted_trip_death = tracker.trip_death_pending == true
        else
            emitted_trip_death = json.null
        end
    end

    return {
        seq = tracker.seq,
        overlay_mode = tracker.overlay_mode,
        phase = effective_phase,
        board_gen = math.floor(tracker.board_gen),
        round = round,
        challenge_level4_battle = challenge_l4,
        turn_in_round = turn_in_round,
        player_level = math.max(1, math.min(20, math.floor(safe_get(prog_sub, "CurrentPlayerLevel") or 1))),
        total_battle_xp = math.max(0, math.floor(safe_get(prog_sub, "CurrentTotalXP") or 0)),
        run_alcohol_consumed = math.max(0, math.floor(safe_get(prog_sub, "CurrentRunAlcoholConsumed") or 0)),
        player_alcohol = math.max(0, math.floor(p_alc)),
        player_alcohol_max = math.max(0, math.floor(p_alc_max)),
        persistent_alcohol_max_bonus = math.floor(safe_get(prog_sub, "PersistentAlcoholMaxBonus") or 0),
        fam_alcohol = math.max(0, math.floor(f_alc)),
        fam_alcohol_max = type(f_alc_max) == "number" and math.max(1, math.floor(f_alc_max)) or json.null,
        lp = math.max(0, math.floor(lp)),
        max_lp = type(raw_max_lp) == "number" and math.max(0, math.floor(raw_max_lp)) or json.null,
        total_busts = type(raw_max_lp) == "number" and math.max(0, math.floor(raw_max_lp) - math.floor(lp)) or json.null,
        coins = math.max(0, math.floor(safe_get(prog_sub, "CurrentCoins") or 0)),
        hand_limit = hand_limit,
        fam_rule_gauge = emitted_gauge,
        fam_rule_gauge_known = fam_gauge_known,
        hoh_attribution_ambiguous = hoh_attribution_ambiguous,
        hoh_board_unattributed = tracker.hoh_board_unattributed,
        reroll_count = paid_rerolls,
        free_changes_left = free_changes_left,
        ui_reroll_cost = (finite(ui_cost) and ui_cost >= 0) and math.floor(ui_cost) or json.null,
        double_fist_remaining = double_fist_rem,
        double_fist_proc_pct = 0,
        first_player_pick = first_player_pick,
        bell_of_confusion_active = tracker.bell_of_confusion_active,
        bell_proc_pct = 0,
        skip_player_pick = tracker.skip_player_pick,
        pukey_kiss_active = pk_status or tracker.pukey_kiss_active,
        pukey_kiss_keep_checks = math.max(0, math.floor(pk_keep_checks)),
        pending_draw_checks = math.max(0, math.floor(pending_draw_checks)),
        pending_doping_casts = tracker.pending_doping_casts,
        locked_trick_skill_id = locked_id,
        req_alcohol_addition = math.floor(safe_get(rest, "RequiredAlcoholAddition") or 0),
        trick_coin_cost = math.max(0, math.floor(trick_coin_cost)),
        fam_change_count = math.min(255, math.max(0, math.floor(tracker.fam_change_count))),
        pending_fam_base_cost = pending_fam_base_cost,
        unlocked_drink_ids = unlocked_drinks,
        skill_ranks = skill_ranks,
        owned_unique_soul_ids = owned_souls,
        active_fam_rule_ids = active_fam,
        pending_fam_rule_ids = pending_fam,
        hand = hand,
        discard_selection_uncertain = (effective_phase == "DiscardExcess" and not discard_state.consistent),
        dealt_drink_ids = dealt_ids,
        glasses = glasses,
        shop_is_lose = is_lose,
        trip_death_pending = emitted_trip_death,
        shop_searches_left = math.floor(shop_searches),
        shop_total_offers = shop_total,
        shop_scanned_soul_ids = shop_scanned,
        force_shop_advise = tracker.shop_force_advise,
        passive_totals = passive_totals_obj and build_round_modifiers(passive_totals_obj) or json.null,
        round_mods = build_round_modifiers(active_totals_obj),
        next_round_mods = build_round_modifiers(nil),
        pending_next_round_soul_ids = pending_next_round_soul_ids,
        next_round_draw_soul_id = json.null,
        next_round_draw_count = 0,
    }, discard_state, {
        status_check_open = status_check_open,
        run_skill_visible = run_skill_visible,
    }
end

local function append_trace(encoded)
    local f = assert(io.open(TRACE_PATH, "ab"))
    if (f:seek("end") or 0) + #encoded + 1 > TRACE_MAX_BYTES then
        assert(f:close())
        local previous = RUNTIME_DIR .. "trace.prev.jsonl"
        os.remove(previous)
        assert(os.rename(TRACE_PATH, previous))
        f = assert(io.open(TRACE_PATH, "wb"))
    end
    local written, err = f:write(encoded, "\n")
    assert(f:close())
    assert(written, err)
end

local function write_file_atomic(tmp_path, dst_path, content)
    local f = assert(io.open(tmp_path, "wb"))
    local written, err = f:write(content)
    assert(f:close())
    assert(written, err)
    for attempt = 1, 4 do
        local ok, rename_err = os.rename(tmp_path, dst_path)
        if ok then return end
        if attempt == 4 then error(rename_err or "os.rename failed") end
        -- Windows rename cannot replace an existing destination.
        os.remove(dst_path)
    end
end

local function write_state_if_changed()
    ensure_bp_hooks_installed()
    local snap, discard_state, overlay_block = build_live_snapshot()
    -- Compare without seq first so unchanged ticks never bump seq.
    snap.seq = 0
    snap.hook_events = {}
    local body_key = json.encode(snap)
    if body_key == tracker.last_state_json then
        return snap.phase, tracker.seq, snap.shop_is_lose == true, true, discard_state, overlay_block
    end

    local next_seq = tracker.seq + 1
    snap.seq = next_seq
    snap.hook_events = drain_hook_events()
    local encoded = json.encode(snap)

    local ok, err = pcall(write_file_atomic, STATE_TMP_PATH, STATE_PATH, encoded)
    if ok then
        if snap.phase ~= "Idle" or tracker.last_written_phase ~= "Idle" then
            local traced, trace_err = pcall(append_trace, encoded)
            if not traced then
                log_diag("trace append failed: " .. tostring(trace_err))
            end
        end
        tracker.last_written_phase = snap.phase
        tracker.seq = next_seq
        tracker.last_state_json = body_key
        tracker.write_fail_streak = 0
    else
        tracker.hook_events = snap.hook_events
        tracker.write_fail_streak = tracker.write_fail_streak + 1
        if tracker.write_fail_streak == 5 then
            log_diag("write state.json failed (x5): " .. tostring(err))
        end
    end
    return snap.phase, tracker.seq, snap.shop_is_lose == true, ok, discard_state, overlay_block
end

local function q(v)
    return math.floor(v / 2 + 0.5) * 2
end

local function rect(x0, y0, x1, y1)
    if finite(x0) and finite(y0) and finite(x1) and finite(y1) and x1 > x0 + 2 and y1 > y0 + 2 then
        return json.object({ x0 = q(x0), y0 = q(y0), x1 = q(x1), y1 = q(y1) })
    end
end

local function xy(v)
    if not v then return end
    local ok, x, y = pcall(function() return v.X, v.Y end)
    if ok and finite(x) and finite(y) then return { X = x, Y = y } end
end

local function xyz(v)
    if not v then return end
    local ok, x, y, z = pcall(function() return v.X, v.Y, v.Z end)
    if ok and finite(x) and finite(y) and finite(z) then return { X = x, Y = y, Z = z } end
end

-- UE4SS may fill output arguments in place or return them after the function result.
local function viewport_size(pc)
    if not is_valid_uobj(pc) then return 0, 0 end
    local x, y = {}, {}
    local ok, a, b, c = pcall(function() return pc:GetViewportSize(x, y) end)
    if not ok then return 0, 0 end
    local w, h = x.SizeX or x.X, y.SizeY or y.Y
    if finite(a) and finite(b) then
        w, h = a, b
    elseif finite(b) and finite(c) then
        w, h = b, c
    end
    if finite(w) and finite(h) and w > 0 and h > 0 then return q(w), q(h) end
    return 0, 0
end

local function project_world(pc, loc, vp_w, vp_h)
    if not xyz(loc) then return end
    local out = {}
    local ok, projected, result = pcall(function() return pc:ProjectWorldLocationToScreen(loc, out, true) end)
    if not ok or projected ~= true then return end
    local pt = xy(out) or xy(result)
    if not pt then return end
    if vp_w > 0 and vp_h > 0
        and (pt.X < -400 or pt.X > vp_w + 400 or pt.Y < -400 or pt.Y > vp_h + 400)
    then return end
    return pt
end

local function raised(loc, dz)
    local pt = xyz(loc)
    if not pt then return end
    pt.Z = pt.Z + dz
    return pt
end

local function project_aabb_rect(orig, ext, project, vp_w, vp_h)
    if not orig or not ext then return end
    local ex, ey, ez = math.abs(ext.X), math.abs(ext.Y), math.abs(ext.Z)
    if ex < 0.01 and ey < 0.01 and ez < 0.01 then return end
    local min_x, min_y = math.huge, math.huge
    local max_x, max_y = -math.huge, -math.huge
    local hits = 0
    for _, sx in ipairs({ -1, 1 }) do
        for _, sy in ipairs({ -1, 1 }) do
            for _, sz in ipairs({ -1, 1 }) do
                local pt = project({ X = orig.X + sx * ex, Y = orig.Y + sy * ey, Z = orig.Z + sz * ez })
                if pt then
                    hits = hits + 1
                    if pt.X < min_x then min_x = pt.X end
                    if pt.Y < min_y then min_y = pt.Y end
                    if pt.X > max_x then max_x = pt.X end
                    if pt.Y > max_y then max_y = pt.Y end
                end
            end
        end
    end
    if hits < 2 then return end
    if vp_w > 0 and vp_h > 0 then
        min_x = math.max(0, min_x)
        min_y = math.max(0, min_y)
        max_x = math.min(vp_w, max_x)
        max_y = math.min(vp_h, max_y)
    end
    if max_x - min_x < 12 or max_y - min_y < 12 then return end
    return rect(min_x, min_y, max_x, max_y)
end

local kismet_sys
local function get_kismet_sys()
    if not is_valid_uobj(kismet_sys) and StaticFindObject then
        local ok, obj = pcall(StaticFindObject, "/Script/Engine.Default__KismetSystemLibrary")
        if ok then kismet_sys = obj end
    end
    return kismet_sys
end

local kismet_text
local function get_kismet_text()
    if not is_valid_uobj(kismet_text) and StaticFindObject then
        local ok, obj = pcall(StaticFindObject, "/Script/Engine.Default__KismetTextLibrary")
        if ok then kismet_text = obj end
    end
    return kismet_text
end

local function component_bounds_rect(comp, project, vp_w, vp_h)
    local sys = get_kismet_sys()
    if not is_valid_uobj(sys) or not is_valid_uobj(comp) then return end
    local orig, ext, rad = {}, {}, {}
    local ok, a, b = pcall(function() return sys:GetComponentBounds(comp, orig, ext, rad) end)
    if not ok then return end
    return project_aabb_rect(xyz(orig) or xyz(a), xyz(ext) or xyz(b), project, vp_w, vp_h)
end

local function actor_bounds_rect(actor, project, vp_w, vp_h)
    if not is_valid_uobj(actor) then return end
    local orig, ext = {}, {}
    local ok, a, b = pcall(function() return actor:GetActorBounds(false, orig, ext) end)
    if not ok then return end
    return project_aabb_rect(xyz(orig) or xyz(a), xyz(ext) or xyz(b), project, vp_w, vp_h)
end

local function widget_ptr(w)
    if not widget_is_visible(w) then
        return nil
    end
    local addr = safe_call(w, "GetAddress")
    if valid_ptr_addr(addr) then
        return (math.type and math.type(addr) == "integer") and addr or math.floor(addr)
    end
end

local function widget_has_name(w, name)
    if not is_valid_uobj(w) then return false end
    if safe_fname_str(safe_call(w, "GetFName")) == name then
        return true
    end
    local full = safe_call(w, "GetFullName")
    if type(full) == "string" then
        local tail = full:match("[%.%:]([^%.%:]+)$")
        if (tail or full) == name then
            return true
        end
    end
    return false
end

local function find_child_widget(widget, name)
    if not is_valid_uobj(widget) or type(name) ~= "string" then return end
    local direct = safe_get(widget, name)
    if is_valid_uobj(direct) then return direct end
    local tree = safe_get(widget, "WidgetTree")
    local root = widget
    if is_valid_uobj(tree) then
        local found = nil
        foreach_tarray(safe_get(tree, "AllWidgets"), function(_, child)
            if not found and widget_has_name(child, name) then
                found = child
            end
        end)
        if found then return found end
        local tree_root = safe_get(tree, "RootWidget")
        if is_valid_uobj(tree_root) then
            root = tree_root
        end
    end
    local queue, head, visited = { root }, 1, 0
    while head <= #queue and visited < 256 do
        local cur = queue[head]
        head = head + 1
        if is_valid_uobj(cur) then
            visited = visited + 1
            if cur ~= widget and widget_has_name(cur, name) then
                return cur
            end
            local count = safe_call(cur, "GetChildrenCount")
            if finite(count) and count > 0 then
                for i = 0, math.min(63, math.floor(count) - 1) do
                    local child = safe_call(cur, "GetChildAt", i)
                    if is_valid_uobj(child) then
                        queue[#queue + 1] = child
                    end
                end
            end
        end
    end
end

local EXIT_CONFIRM_TEXTS = {
    ["次のラウンドに挑む"] = true,
    ["Challenge the Next Round"] = true,
    ["挑战下一轮"] = true,
    ["挑戰下一局"] = true,
    ["다음 라운드에 도전한다"] = true,
    ["Tenter la manche suivante"] = true,
    ["Die nächste Runde angehen"] = true,
    ["Podejmij wyzwanie następnej rundy"] = true,
    ["Начать следующий раунд"] = true,
    ["Avançar para a próxima rodada"] = true,
    ["Desafiarla en la siguiente ronda"] = true,
    ["Desafiar la siguiente ronda"] = true,
    ["Affronta il prossimo round"] = true,
    ["Sonraki raunta meydan oku"] = true,
    ["ท้าประลองรอบถัดไป"] = true,
    ["ファムと勝負"] = true,
    ["Challenge Femme"] = true,
    ["和梵一决胜负"] = true,
    ["挑戰法姆"] = true,
    ["팜과 내기"] = true,
    ["Affronter Femme"] = true,
    ["Gegen Femme antreten"] = true,
    ["Zmierz się z Femme"] = true,
    ["Сыграть с Фамм"] = true,
    ["Jogar contra Femme"] = true,
    ["Competir contra Femme."] = true,
    ["Desafiar a Femme"] = true,
    ["Sfida Femme"] = true,
    ["Femme ile Kapış"] = true,
    ["ประลองกับ Femme"] = true,
}

local EXIT_CONTINUE_TEXTS = {
    ["探索を続ける"] = true,
    ["Continue Exploring"] = true,
    ["继续探索"] = true,
    ["繼續探索"] = true,
    ["계속 탐색"] = true,
    ["Poursuivre vos recherches"] = true,
    ["Weiter erkunden"] = true,
    ["Kontynuuj eksplorację"] = true,
    ["Продолжить исследование"] = true,
    ["Continuar explorando"] = true,
    ["Seguir con la búsqueda."] = true,
    ["Seguir explorando"] = true,
    ["Continua ad esplorare"] = true,
    ["Keşfetmeye Devam Et"] = true,
    ["สำรวจต่อ"] = true,
}

local function safe_ftext_str(ftext)
    if ftext == nil then
        return nil
    end
    local s = nil
    pcall(function()
        if type(ftext) == "string" then
            s = ftext
        elseif ftext.ToString then
            s = ftext:ToString()
        end
    end)
    if type(s) ~= "string" or s == "" then
        local lib = get_kismet_text()
        if is_valid_uobj(lib) then
            pcall(function()
                s = lib:Conv_TextToString(ftext)
            end)
        end
    end
    if type(s) ~= "string" then
        return nil
    end
    s = s:gsub("<[^>]*>", "")
    s = s:match("^%s*(.-)%s*$")
    if s ~= "" then
        return s
    end
    return nil
end

local function match_exit_role(text)
    if EXIT_CONFIRM_TEXTS[text] then
        return "confirm"
    end
    if EXIT_CONTINUE_TEXTS[text] then
        return "continue"
    end
    return nil
end

local function choice_button_role(button)
    if not widget_is_attached_to_screen(button) then
        return nil, nil
    end
    local first_text = nil
    local candidates = {
        safe_get(button, "NavText"),
        safe_get(button, "NavRichText"),
    }
    for i = 1, 2 do
        local w = candidates[i]
        if widget_is_attached_to_screen(w) then
            local text = safe_ftext_str(safe_call(w, "GetText"))
            if text then
                first_text = first_text or text
                local role = match_exit_role(text)
                if role then
                    return role, text
                end
            end
        end
    end
    local queue, head, visited = { button }, 1, 0
    while head <= #queue and visited < 64 do
        local cur = queue[head]
        head = head + 1
        if is_valid_uobj(cur) and (cur == button or widget_is_visible(cur)) then
            visited = visited + 1
            if cur ~= button then
                local text = safe_ftext_str(safe_call(cur, "GetText"))
                if text then
                    first_text = first_text or text
                    local role = match_exit_role(text)
                    if role then
                        return role, text
                    end
                end
            end
            local count = safe_call(cur, "GetChildrenCount")
            if finite(count) and count > 0 then
                for i = 0, math.min(31, math.floor(count) - 1) do
                    local child = safe_call(cur, "GetChildAt", i)
                    if is_valid_uobj(child) and widget_is_visible(child) then
                        queue[#queue + 1] = child
                    end
                end
            end
        end
    end
    return nil, first_text
end

local function append_unique_widget(out, seen_addrs, seen_objs, w)
    if not is_valid_uobj(w) then
        return false
    end
    local addr = safe_call(w, "GetAddress")
    if valid_ptr_addr(addr) then
        addr = (math.type and math.type(addr) == "integer") and addr or math.floor(addr)
        if seen_addrs[addr] then
            return false
        end
        seen_addrs[addr] = true
    else
        for i = 1, #seen_objs do
            if same_uobj(seen_objs[i], w) then
                return false
            end
        end
        seen_objs[#seen_objs + 1] = w
    end
    out[#out + 1] = w
    return true
end

local function widget_has_visible_choice_buttons(w)
    if not widget_is_attached_to_screen(w) then
        return false
    end
    local found = false
    foreach_tarray(safe_get(w, "ChoiceButtons"), function(_, button)
        if widget_is_attached_to_screen(button) then
            found = true
        end
    end)
    return found
end

local function collect_wb_choise_simple_roots(primary)
    local roots, seen_addrs, seen_objs = {}, {}, {}
    for i = 1, #primary do
        local w = primary[i]
        if widget_is_attached_to_screen(w) and widget_has_visible_choice_buttons(w) then
            return { w }
        end
    end
    for i = 1, #primary do
        local w = primary[i]
        if widget_is_attached_to_screen(w) then
            append_unique_widget(roots, seen_addrs, seen_objs, w)
        end
    end
    if FindAllOf then
        local ok, list = pcall(FindAllOf, "WB_ChoiseSimple_C")
        if ok and type(list) == "table" then
            for _, cand in ipairs(list) do
                if is_valid_uobj(cand) then
                    local nm = safe_call(cand, "GetFullName")
                    if (type(nm) ~= "string" or not nm:find("Default__", 1, true))
                        and widget_is_attached_to_screen(cand)
                    then
                        append_unique_widget(roots, seen_addrs, seen_objs, cand)
                    end
                end
            end
        end
    end
    return roots
end

local function collect_wb_choise_roots(primary)
    local roots, seen_addrs, seen_objs = {}, {}, {}
    for i = 1, #primary do
        local w = primary[i]
        if widget_is_attached_to_screen(w) then
            append_unique_widget(roots, seen_addrs, seen_objs, w)
        end
    end
    if FindAllOf then
        local ok, list = pcall(FindAllOf, "WB_Choise_C")
        if ok and type(list) == "table" then
            for _, cand in ipairs(list) do
                if is_valid_uobj(cand) then
                    local nm = safe_call(cand, "GetFullName")
                    if (type(nm) ~= "string" or not nm:find("Default__", 1, true))
                        and widget_is_attached_to_screen(cand)
                    then
                        append_unique_widget(roots, seen_addrs, seen_objs, cand)
                    end
                end
            end
        end
    end
    return roots
end

local function extract_hand_choice_ptrs(widget)
    if not widget_is_attached_to_screen(widget) then
        return nil, nil, false
    end
    local left_ptr, right_ptr = nil, nil
    local left_vis, right_vis = false, false
    local left_root = safe_get(widget, "Root_Hand_Left")
    if widget_is_visible(left_root) then
        left_vis = true
        left_ptr = widget_ptr(find_child_widget(left_root, "Root_Hand_Left_text"))
    end
    local right_root = safe_get(widget, "Root_Hand_Right")
    if widget_is_visible(right_root) then
        right_vis = true
        right_ptr = widget_ptr(find_child_widget(right_root, "Root_Hand_text_Right"))
    end
    return left_ptr, right_ptr, (left_vis or right_vis)
end

local function measure_hand(screen, widget_ptrs, main_sub, is_discard_phase, discard_state)
    local hand = safe_get(safe_get(main_sub, "MainGameDirector"), "HandCardsWidget")
    local hs = discard_state or read_hand_snapshot(
        find_subsystem("BCS_PlayerProgressSubsystem"),
        hand,
        is_discard_phase == true,
        nil,
        false
    )
    screen.discard_mode = hs.active
    screen.discard_selected_count = hs.selected_count
    screen.discard_required_count = hs.required_count
    screen.discard_can_confirm = hs.can_confirm

    if not widget_is_attached_to_screen(hand) then
        return
    end
    local right = find_child_widget(hand, "WB_ChoiseHandItem_Right")
    if widget_is_visible(right) then
        local right_root = safe_get(right, "Root_Hand_Right")
        if widget_is_visible(right_root) then
            widget_ptrs.right_button = widget_ptr(find_child_widget(right_root, "WidgetSwitcher_Image_Right")) or json.null
        end
    end

    local switcher = find_child_widget(hand, "WidgetSwitcher")
    local panel = safe_call(switcher, "GetActiveWidget")
    local count = safe_call(panel, "GetChildrenCount")
    if not finite(count) or count <= 0 then return end
    local by_address = {}
    for i = 1, #hs.cards do
        local c = hs.cards[i]
        if c.addr then by_address[c.addr] = c end
    end
    for i = 0, count - 1 do
        local widget = safe_call(panel, "GetChildAt", i)
        local skill_uobj = safe_get(widget, "SkillData") or safe_get(widget, "SkillItemData")
        local addr = safe_call(skill_uobj, "GetAddress")
        local entry = by_address[addr]
        local ptr = entry and widget_is_visible(widget) and widget_ptr(find_child_widget(widget, "Image"))
        if ptr then
            widget_ptrs.hand_cards[#widget_ptrs.hand_cards + 1] = json.object({
                slot = entry.slot, skill_id = entry.skill_id, sealed = entry.sealed,
                selected = (entry.selected == true),
                addr = ptr,
            })
        end
    end
    table.sort(widget_ptrs.hand_cards, function(a, b) return a.slot < b.slot end)
end

local function measure_glass(g, project, vp_w, vp_h)
    local flip = safe_get(g, "PaperFlipbook_Glass")
    local bounds = component_bounds_rect(flip, project, vp_w, vp_h)
    if not bounds then
        local flip_loc = (is_valid_uobj(flip) and xyz(safe_call(flip, "K2_GetComponentLocation")))
            or raised(safe_call(g, "K2_GetActorLocation"), -10)
        if not flip_loc then return end
        local bot = project(raised(flip_loc, -10))
        local top = project(raised(flip_loc, 10))
        local mid = project(flip_loc) or bot or top
        if not mid then return end
        local h = (bot and top) and math.max(40, math.abs(bot.Y - top.Y)) or 110
        local half = math.floor(math.floor(h * 0.75) / 2)
        local y0 = (top and top.Y or (mid.Y - math.floor(h / 2))) - math.floor(h * 0.12)
        local y1 = (bot and bot.Y or (mid.Y + math.floor(h / 2))) + math.floor(h * 0.12)
        bounds = rect(mid.X - half, y0, mid.X + half, y1)
    end
    if not bounds then return end
    return json.object({ rect = bounds, label_x = q((bounds.x0 + bounds.x1) / 2), label_y = q(bounds.y0 - 20) })
end

local function has_line_of_sight(pc, actor)
    if not is_valid_uobj(pc) or not is_valid_uobj(actor) then return false end
    return safe_call(pc, "LineOfSightTo", actor, { X = 0, Y = 0, Z = 0 }, false) == true
        or safe_call(pc, "LineOfSightTo", actor) == true
end

local function is_shop_actor_visible(pc, outline, obj)
    if is_valid_uobj(outline) then
        return safe_call(outline, "WasRecentlyRendered", 0.05) == true
    end
    return safe_call(obj, "WasRecentlyRendered", 0.05) == true or has_line_of_sight(pc, obj)
end

local function shop_actor_bounds_rect(obj, outline, project, vp_w, vp_h)
    local bounds = actor_bounds_rect(outline, project, vp_w, vp_h)
    if bounds then return bounds end
    local box = safe_get(obj, "Box")
    if is_valid_uobj(box) then
        local orig = xyz(safe_call(box, "K2_GetComponentLocation"))
        local ext = xyz(safe_call(box, "GetScaledBoxExtent"))
        bounds = project_aabb_rect(orig, ext, project, vp_w, vp_h)
        if bounds then return bounds end
    end
    return actor_bounds_rect(obj, project, vp_w, vp_h)
end

local function measure_shop(screen, pc, main_sub, search, current, active, project, vp_w, vp_h, shop_is_lose)

    if not shop_is_lose then
        local bartender = is_valid_uobj(main_sub) and safe_get(main_sub, "Bartender") or nil
        if is_valid_uobj(bartender) then
            local flip = safe_get(bartender, "PaperFlipbook_Front")
            local visible
            if is_valid_uobj(flip) then
                visible = safe_call(flip, "WasRecentlyRendered", 0.05) == true
            else
                visible = safe_call(bartender, "WasRecentlyRendered", 0.05) == true
            end
            if visible then
                local bounds = component_bounds_rect(flip, project, vp_w, vp_h)
                    or actor_bounds_rect(bartender, project, vp_w, vp_h)
                if bounds then
                    screen.shop_exit = bounds
                end
            end
        end
    end

    foreach_tarray(safe_get(search, "InteractObjects"), function(_, obj)
        if not is_valid_uobj(obj) or safe_get(obj, "bCanInteract") == false then return end
        local pid = safe_get(obj, "InteractPointID")
        if not finite(pid) then return end
        pid = math.floor(pid)
        if pid == 1 then return end
        local outline = safe_get(obj, "OutlineActor")
        if not is_shop_actor_visible(pc, outline, obj) then return end

        local is_win_exit = (not shop_is_lose) and pid == 13 and screen.shop_exit == json.null
        local is_lose_exit = shop_is_lose and pid == 15
        local is_spot = active[pid] and not tracker.shop_bought_by_point[pid]
        if not (is_win_exit or is_lose_exit or is_spot) then return end

        local bounds = shop_actor_bounds_rect(obj, outline, project, vp_w, vp_h)
        if not bounds then return end
        if is_win_exit or is_lose_exit then
            screen.shop_exit = bounds
        end
        if is_spot then
            local id = tracker.shop_scanned_by_point[pid]
            screen.shop_spots[#screen.shop_spots + 1] = json.object({
                point_id = pid, rect = bounds, inspected = id ~= nil,
                soul_id = id or json.null, is_interacting = same_uobj(obj, current),
            })
        end
    end)
end

local function has_visible_coinflip()
    if FindAllOf then
        local ok, list = pcall(FindAllOf, "WB_CoinFlip_C")
        if ok and type(list) == "table" then
            for _, w in ipairs(list) do
                if is_valid_uobj(w) then
                    local name = safe_call(w, "GetFullName")
                    if (type(name) ~= "string" or not name:find("Default__", 1, true))
                        and widget_is_visible(w)
                        and safe_call(w, "IsInViewport") ~= false
                    then
                        return true
                    end
                end
            end
            return false
        end
    end
    if FindFirstOf then
        local ok, coin = pcall(FindFirstOf, "WB_CoinFlip_C")
        return ok and widget_is_visible(coin)
            and safe_call(coin, "IsInViewport") ~= false
    end
    return false
end

local function build_screen_layout(effective_phase, state_seq, shop_is_lose, discard_state, overlay_block)
    local pc = find_subsystem("BP_PlayerController_MainGame_C") or find_subsystem("PlayerController")
    local w, h = viewport_size(pc)
    local screen = json.object({
        state_seq = math.floor(state_seq or 0),
        viewport_w = w, viewport_h = h,
        choice_left = json.null, choice_right = json.null, right_button = json.null,
        hand_cards = {}, discard_mode = false, discard_selected_count = 0,
        discard_required_count = 0, discard_can_confirm = false,
        glasses = { json.null, json.null, json.null }, waiting_glass_select = false,
        hoh_coinflip_open = false, shop_spots = {}, shop_exit = json.null,
        shop_popup_open = false, shop_confirm_yes = json.null, shop_confirm_no = json.null,
        shop_exit_menu_open = false, shop_exit_confirm = json.null, shop_exit_continue = json.null,
        shop_interacting_point_id = json.null, shop_interacting_soul_id = json.null,
    })
    local widget_ptrs = json.object({
        choice_left = json.null, choice_right = json.null, right_button = json.null,
        shop_confirm_yes = json.null, shop_confirm_no = json.null,
        shop_exit_confirm = json.null, shop_exit_continue = json.null, hand_cards = {},
    })
    local search_sub, current
    local active_soul_points = {}
    local cur_is_soul_spot = false
    if effective_phase == "SoulShop" then
        local soul = find_subsystem("BCS_SoulSubsystem")
        -- Only point IDs are public. Never unwrap assignment values for geometry.
        foreach_tmap(safe_get(soul, "SearchAssignments"), function(k)
            active_soul_points[k] = true
        end, function() return false end)
        search_sub = find_subsystem("BCS_SearchModeSubsystem")
        current = is_valid_uobj(search_sub) and safe_get(search_sub, "CurrentInteractingObject") or nil
        if is_valid_uobj(current) then
            local cur_pid = safe_get(current, "InteractPointID")
            if finite(cur_pid) then
                cur_pid = math.floor(cur_pid)
                screen.shop_interacting_point_id = cur_pid
                cur_is_soul_spot = active_soul_points[cur_pid] == true
            else
                cur_pid = nil
            end
            if cur_is_soul_spot then
                local cur_sid = tracker.shop_scanned_by_point[cur_pid]
                    or safe_fname_str(safe_get(safe_get(current, "Soul DataAsset"), "SoulID"))
                if type(cur_sid) == "string" and cur_sid ~= "" then
                    screen.shop_interacting_soul_id = cur_sid
                end
                local cur_wb = safe_get(current, "WB Choise")
                local cur_dlg = safe_get(current, "WB Dialoge")
                local cur_confirm = safe_get(current, "WB Confirm")
                local left_ptr, right_ptr, any_hand = extract_hand_choice_ptrs(cur_wb)
                if any_hand or widget_is_attached_to_screen(cur_wb) or widget_is_attached_to_screen(cur_dlg) or widget_is_attached_to_screen(cur_confirm) then
                    screen.shop_popup_open = true
                    widget_ptrs.shop_confirm_no = left_ptr or json.null
                    widget_ptrs.shop_confirm_yes = right_ptr or json.null
                end
            end
        end
    end
    if not pc then return screen, widget_ptrs end
    local function project(loc)
        return project_world(pc, loc, w, h)
    end
    local nav = safe_get(pc, "UINavPC")
    local active = safe_call(nav, "GetActiveWidget")
    local sub = safe_call(nav, "GetActiveSubWidget")
    for _, widget in ipairs({ active or false, sub or false }) do
        if is_valid_uobj(widget) then
            local name = safe_call(widget, "GetFullName")
            local coinflip = (type(name) == "string" and name:find("WB_CoinFlip", 1, true))
                or safe_class_name(widget):find("WB_CoinFlip", 1, true)
            if coinflip and widget_is_attached_to_screen(widget) then
                screen.hoh_coinflip_open = true
            end
        end
    end
    if effective_phase == "BoardReroll" or effective_phase == "FamRuleSuggest" then
        local wb_a = is_valid_uobj(tracker.board_ability) and safe_get(tracker.board_ability, "WB Choise") or nil
        local wb_b = is_valid_uobj(tracker.board_ability) and safe_get(tracker.board_ability, "WB_Choise") or nil
        for _, widget in ipairs(collect_wb_choise_roots({ active or false, sub or false, wb_a or false, wb_b or false })) do
            local left_ptr, right_ptr = extract_hand_choice_ptrs(widget)
            if widget_ptrs.choice_left == json.null and left_ptr then
                widget_ptrs.choice_left = left_ptr
            end
            if widget_ptrs.choice_right == json.null and right_ptr then
                widget_ptrs.choice_right = right_ptr
            end
            if widget_ptrs.choice_left ~= json.null and widget_ptrs.choice_right ~= json.null then
                break
            end
        end
    elseif effective_phase == "SoulShop" then
        local popup_candidates = nil
        if cur_is_soul_spot then
            popup_candidates = collect_wb_choise_roots({ active or false, sub or false })
        elseif not is_valid_uobj(current) then
            popup_candidates = { active or false, sub or false }
        end
        if popup_candidates and (not screen.shop_popup_open
            or widget_ptrs.shop_confirm_no == json.null
            or widget_ptrs.shop_confirm_yes == json.null)
        then
            for _, widget in ipairs(popup_candidates) do
                local left_ptr, right_ptr, any_hand = extract_hand_choice_ptrs(widget)
                if any_hand then
                    screen.shop_popup_open = true
                    if widget_ptrs.shop_confirm_no == json.null and left_ptr then
                        widget_ptrs.shop_confirm_no = left_ptr
                    end
                    if widget_ptrs.shop_confirm_yes == json.null and right_ptr then
                        widget_ptrs.shop_confirm_yes = right_ptr
                    end
                    if widget_ptrs.shop_confirm_no ~= json.null
                        and widget_ptrs.shop_confirm_yes ~= json.null
                    then
                        break
                    end
                end
            end
        end
        if not screen.shop_popup_open then
            for _, widget in ipairs(collect_wb_choise_simple_roots({ active or false, sub or false })) do
                if widget_is_attached_to_screen(widget) then
                    local buttons = {}
                    foreach_tarray(safe_get(widget, "ChoiceButtons"), function(_, button)
                        buttons[#buttons + 1] = button
                    end)
                    if #buttons >= 2 then
                        local confirm_btn, continue_btn = nil, nil
                        for _, button in ipairs(buttons) do
                            local role = choice_button_role(button)
                            if role == "confirm" then
                                confirm_btn = button
                            elseif role == "continue" then
                                continue_btn = button
                            end
                        end
                        if confirm_btn and continue_btn then
                            screen.shop_exit_menu_open = true
                            widget_ptrs.shop_exit_confirm = widget_ptr(confirm_btn) or json.null
                            widget_ptrs.shop_exit_continue = widget_ptr(continue_btn) or json.null
                            break
                        end
                    end
                end
            end
        end
    end
    local status_check_open
    local run_skill_visible
    if overlay_block ~= nil then
        status_check_open = overlay_block.status_check_open == true
        run_skill_visible = overlay_block.run_skill_visible == true
    else
        local status_sub = find_subsystem("BCS_StatusCheckSubsystem")
        status_check_open = is_valid_uobj(status_sub) and (safe_call(status_sub, "IsStatusCheckOpen") == true)
        run_skill_visible = nil
    end
    if status_check_open then
        screen.hoh_coinflip_open = false
    elseif not screen.hoh_coinflip_open
        and (effective_phase == "TrickPhase"
            or effective_phase == "Resolving"
            or (effective_phase == "SelectGlass" and tracker.hoh_cast_pending))
    then
        screen.hoh_coinflip_open = has_visible_coinflip()
    end
    local main = find_subsystem("BCS_MainGameSubsystem")
    if effective_phase == "SoulShop" then
        if not screen.shop_popup_open and not screen.shop_exit_menu_open then
            measure_shop(screen, pc, main, search_sub, current, active_soul_points, project, w, h, shop_is_lose == true)
        end
    elseif effective_phase ~= "Idle" then
        if effective_phase == "TrickPhase" or effective_phase == "DiscardExcess" then
            measure_hand(screen, widget_ptrs, main, effective_phase == "DiscardExcess", discard_state)
        end
        local player = safe_get(main, "Player")
        local glasses = read_visual_glasses(main)
        local sel_sub = find_subsystem("BCS_ActorSelectionSubsystem")
        local sel_enabled, ok_sel = safe_call(sel_sub, "IsSelectionEnabled")
        local trick_glass_phase = (effective_phase == "TrickPhase")
            or (effective_phase == "Resolving" and tracker.phase == "TrickPhase")
        if run_skill_visible == nil and trick_glass_phase then
            run_skill_visible = has_visible_run_skill()
        end
        local allow_trick_glass_wait = trick_glass_phase
            and not status_check_open
            and not screen.hoh_coinflip_open
            and not run_skill_visible
            and (
                (ok_sel and sel_enabled == true)
                or (not ok_sel
                    and effective_phase == "TrickPhase"
                    and widget_ptrs.right_button == json.null
                    and #widget_ptrs.hand_cards == 0)
            )
        for i = 1, 3 do
            local glass = glasses[i]
            if glass then
                if allow_trick_glass_wait and safe_get(glass, "WaitSelectForSkill") == true then
                    screen.waiting_glass_select = true
                end
                local owner = safe_get(glass, "SelectedBy")
                if not is_valid_uobj(owner) or same_uobj(owner, player) then
                    screen.glasses[i] = measure_glass(glass, project, w, h) or json.null
                end
            end
        end
    end
    return screen, widget_ptrs
end

local function has_any_widget_ptr(ptrs)
    return ptrs.choice_left ~= json.null
        or ptrs.choice_right ~= json.null
        or ptrs.right_button ~= json.null
        or ptrs.shop_confirm_yes ~= json.null
        or ptrs.shop_confirm_no ~= json.null
        or ptrs.shop_exit_confirm ~= json.null
        or ptrs.shop_exit_continue ~= json.null
        or #ptrs.hand_cards > 0
end

local function write_screen_if_changed(phase, state_seq, shop_is_lose, discard_state, overlay_block)
    local screen, widget_ptrs = build_screen_layout(phase, state_seq, shop_is_lose, discard_state, overlay_block)
    local body = json.encode(json.object({ layout = screen, widget_ptrs = widget_ptrs }))
    local changed = body ~= tracker.last_screen_req_body
    local write_ok = true
    if changed then
        local next_seq = tracker.screen_req_seq + 1
        local encoded = json.encode(json.object({
            req_seq = next_seq,
            layout = screen,
            widget_ptrs = widget_ptrs,
        }))
        local ok, err = pcall(write_file_atomic, SCREEN_REQ_TMP_PATH, SCREEN_REQ_PATH, encoded)
        if ok then
            tracker.screen_req_seq = next_seq
            tracker.last_screen_req_body = body
            tracker.screen_write_failed = false
        else
            write_ok = false
            tracker.last_screen_req_body = nil
            if not tracker.screen_write_failed then
                log_diag("write screen_req.json failed: " .. tostring(err))
            end
            tracker.screen_write_failed = true
        end
    end
    if resolve_widgets_fn
        and write_ok
        and not tracker.screen_write_failed
        and (changed or has_any_widget_ptr(widget_ptrs))
    then
        pcall(resolve_widgets_fn)
    end
end

local function update_live_files()
    if not tracker.dll_ok then
        return false
    end
    local phase, state_seq, shop_is_lose, state_ok, discard_state, overlay_block = write_state_if_changed()
    if state_ok then
        write_screen_if_changed(phase, state_seq, shop_is_lose, discard_state, overlay_block)
    end
    return false
end

if LoopInGameThreadWithDelay then
    LoopInGameThreadWithDelay(60, update_live_files)
elseif LoopAsync and ExecuteInGameThread then
    LoopAsync(60, function()
        ExecuteInGameThread(update_live_files)
        return false
    end)
end

-- Hotkeys: F8 cycle overlay mode (full -> win_rate -> off), F7 force SoulShop advise, F9 write reflection diagnostics.
pcall(function()
    if not RegisterKeyBind or not Key or not ExecuteInGameThread then
        return
    end
    RegisterKeyBind(Key.F8, function()
        ExecuteInGameThread(function()
            if tracker.overlay_mode == "full" then
                tracker.overlay_mode = "win_rate"
            elseif tracker.overlay_mode == "win_rate" then
                tracker.overlay_mode = "off"
            else
                tracker.overlay_mode = "full"
            end
            tracker.last_state_json = nil
            write_state_if_changed()
            print("[PukeyHelper] Selected overlay mode: " .. tracker.overlay_mode)
        end)
    end)

    RegisterKeyBind(Key.F7, function()
        ExecuteInGameThread(function()
            if tracker.phase ~= "SoulShop" then
                return
            end
            tracker.shop_force_advise = true
            tracker.last_state_json = nil
            write_state_if_changed()
            print("[PukeyHelper] Forced partial Soul Shop evaluation")
        end)
    end)

    RegisterKeyBind(Key.F9, function()
        ExecuteInGameThread(function()
            ensure_bp_hooks_installed()
            local main_sub = find_subsystem("BCS_MainGameSubsystem")
            local prog_sub = find_subsystem("BCS_PlayerProgressSubsystem")
            local soul_sub = find_subsystem("BCS_SoulSubsystem")
            local search_sub = find_subsystem("BCS_SearchModeSubsystem")
            local status_sub = find_subsystem("BCS_StatusCheckSubsystem")

            local ok_hooks, bad_hooks = 0, {}
            for path, res in pairs(tracker.hook_results) do
                if res == "ok" then
                    ok_hooks = ok_hooks + 1
                else
                    bad_hooks[#bad_hooks + 1] = path .. "=" .. res
                end
            end
            table.sort(bad_hooks)

            log_diag(string.format(
                "F9 diag: dll_ok=%s (%s) notify_ok=%s bp_done=%s hooks_ok=%d hooks_err=%d phase=%s board_gen=%d shuffled=%s main=%s prog=%s soul=%s search=%s status=%s",
                tostring(tracker.dll_ok),
                tostring(tracker.dll_err),
                tostring(tracker.notify_hook_ok),
                tostring(all_bp_hooks_installed),
                ok_hooks,
                #bad_hooks,
                tostring(tracker.phase),
                tracker.board_gen,
                tostring(tracker.is_shuffled),
                tostring(is_valid_uobj(main_sub)),
                tostring(is_valid_uobj(prog_sub)),
                tostring(is_valid_uobj(soul_sub)),
                tostring(is_valid_uobj(search_sub)),
                tostring(is_valid_uobj(status_sub))
            ))
            if #bad_hooks > 0 then
                log_diag("Hook failures: " .. table.concat(bad_hooks, "; "))
            end
            local resolve_diag_raw = nil
            pcall(function()
                for label, path in pairs({ advice = ADVICE_PATH, screen = SCREEN_PATH, resolve_diag = RESOLVE_DIAG_PATH }) do
                    local f = io.open(path, "rb")
                    if f then
                        local raw = f:read("*a")
                        f:close()
                        if raw and raw ~= "" then
                            if label == "resolve_diag" then resolve_diag_raw = raw end
                            log_diag("Current " .. label .. ".json: " .. raw)
                        end
                    end
                end
            end)
            local snap, discard_state, overlay_block = build_live_snapshot()
            log_diag("Live snapshot: " .. json.encode(snap))
            local diag_screen, diag_ptrs = build_screen_layout(snap.phase, snap.seq, snap.shop_is_lose == true, discard_state, overlay_block)
            log_diag("Live screen: " .. json.encode(diag_screen) .. " ptrs=" .. json.encode(diag_ptrs))
            local ab_rerolls = is_valid_uobj(tracker.board_ability) and safe_get(tracker.board_ability, "RerollCount") or nil
            local pc_diag = find_subsystem("BP_PlayerController_MainGame_C") or find_subsystem("PlayerController")
            local nav_diag = safe_get(pc_diag, "UINavPC")
            local act_w = safe_call(nav_diag, "GetActiveWidget")
            local sub_w = safe_call(nav_diag, "GetActiveSubWidget")
            local resolve_fail_summary = "none"
            if resolve_diag_raw and resolve_diag_raw ~= "" then
                local ok_d, d = pcall(json.decode, resolve_diag_raw)
                if not ok_d or not json.is_object(d) or not json.is_array(d.failures) then
                    resolve_fail_summary = "parse_error"
                elseif #d.failures == 0 then
                    resolve_fail_summary = "0"
                else
                    local parts = {}
                    local valid = true
                    for i = 1, #d.failures do
                        local fl = d.failures[i]
                        if not json.is_object(fl) or type(fl.field) ~= "string" or type(fl.guard) ~= "string" then
                            valid = false
                            break
                        end
                        parts[#parts + 1] = string.format("%s:%s", fl.field, fl.guard)
                    end
                    resolve_fail_summary = valid and string.format("%d(%s)", #d.failures, table.concat(parts, ",")) or "parse_error"
                end
            end
            local diag_extra = string.format(
                "Diag extra: resolve_fn=%s resolve_fail=%s ab_rerolls=%s ui_cost=%s free_left=%s active_w=%s sub_w=%s",
                tostring(resolve_widgets_fn ~= nil),
                resolve_fail_summary,
                tostring(ab_rerolls),
                tostring(snap.ui_reroll_cost),
                tostring(snap.free_changes_left),
                tostring(safe_call(act_w, "GetFullName")),
                tostring(safe_call(sub_w, "GetFullName"))
            )
            if snap.phase == "SoulShop" then
                local bartender = is_valid_uobj(main_sub) and safe_get(main_sub, "Bartender") or nil
                local cur_obj = is_valid_uobj(search_sub) and safe_get(search_sub, "CurrentInteractingObject") or nil
                local choice_texts = {}
                for _, w in ipairs(collect_wb_choise_simple_roots({ act_w or false, sub_w or false })) do
                    if widget_is_attached_to_screen(w) then
                        foreach_tarray(safe_get(w, "ChoiceButtons"), function(_, button)
                            if widget_is_attached_to_screen(button) then
                                local role, text = choice_button_role(button)
                                choice_texts[#choice_texts + 1] = string.format("%s(%s)", text or "?", role or "none")
                            end
                        end)
                    end
                end
                diag_extra = diag_extra .. string.format(
                    " bartender=%s cur_pid=%s cur_wb=%s exit_menu=%s choice_texts=%s",
                    tostring(is_valid_uobj(bartender)),
                    tostring(is_valid_uobj(cur_obj) and safe_get(cur_obj, "InteractPointID") or nil),
                    tostring(is_valid_uobj(cur_obj) and is_valid_uobj(safe_get(cur_obj, "WB Choise")) or false),
                    tostring(diag_screen.shop_exit_menu_open),
                    #choice_texts > 0 and table.concat(choice_texts, ",") or "none"
                )
            end
            log_diag(diag_extra)
            print("[PukeyHelper] Wrote diagnostics to " .. DIAG_PATH)
        end)
    end)
end)
