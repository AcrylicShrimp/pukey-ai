-- Pure Lua 5.4 / LuaJIT JSON encoder with deterministic key ordering,
-- finite-number sanitization, explicit `json.null`, and `json.object` support
-- so fixed-size arrays with nulls (e.g. `[null, "SOUL", null]`) and empty maps (`{}`)
-- round-trip cleanly with `serde_json`.

local json = {}

json.null = {}
json.object_mt = {}

function json.object(t)
    return setmetatable(t or {}, json.object_mt)
end

local escape_char_map = {
    ["\\"] = "\\\\",
    ["\""] = "\\\"",
    ["\b"] = "\\b",
    ["\f"] = "\\f",
    ["\n"] = "\\n",
    ["\r"] = "\\r",
    ["\t"] = "\\t",
}

local function escape_char(c)
    return escape_char_map[c] or string.format("\\u%04x", string.byte(c))
end

local function encode_string(s)
    return '"' .. s:gsub('[%z\1-\31\\"]', escape_char) .. '"'
end

local encode_val

local function is_array(t)
    if getmetatable(t) == json.object_mt then
        return false
    end
    local count = 0
    local max_idx = 0
    for k, _ in pairs(t) do
        if type(k) ~= "number" or k < 1 or math.floor(k) ~= k then
            return false
        end
        if k > max_idx then
            max_idx = k
        end
        count = count + 1
    end
    return count == max_idx
end

local function encode_array(t, stack)
    if stack[t] then
        error("circular reference in JSON array")
    end
    stack[t] = true
    local out = {}
    for i = 1, #t do
        out[i] = encode_val(t[i], stack)
    end
    stack[t] = nil
    return "[" .. table.concat(out, ",") .. "]"
end

local function encode_object(t, stack)
    if stack[t] then
        error("circular reference in JSON object")
    end
    stack[t] = true
    local by_key = {}
    local keys = {}
    for k, v in pairs(t) do
        if v ~= nil then
            local ks = tostring(k)
            if by_key[ks] == nil or type(k) == "string" then
                if by_key[ks] == nil then
                    keys[#keys + 1] = ks
                end
                by_key[ks] = v
            end
        end
    end
    table.sort(keys)
    local out = {}
    for i = 1, #keys do
        local ks = keys[i]
        out[#out + 1] = encode_string(ks) .. ":" .. encode_val(by_key[ks], stack)
    end
    stack[t] = nil
    return "{" .. table.concat(out, ",") .. "}"
end

encode_val = function(v, stack)
    if v == nil or v == json.null then
        return "null"
    end
    local tv = type(v)
    if tv == "boolean" then
        return v and "true" or "false"
    elseif tv == "number" then
        -- Sanitize NaN/Inf/-0 so non-Option serde_json fields never fail to parse.
        if v ~= v or v == math.huge or v == -math.huge or v == 0 then
            return "0"
        end
        if math.type and math.type(v) == "integer" then
            return string.format("%d", v)
        end
        if v >= -9007199254740992 and v <= 9007199254740992 and math.floor(v) == v then
            return string.format("%.0f", v)
        end
        return string.format("%.10g", v)
    elseif tv == "string" then
        return encode_string(v)
    elseif tv == "table" then
        if is_array(v) then
            return encode_array(v, stack)
        else
            return encode_object(v, stack)
        end
    else
        error("unsupported JSON type: " .. tv)
    end
end

function json.encode(v)
    return encode_val(v, {})
end

return json
