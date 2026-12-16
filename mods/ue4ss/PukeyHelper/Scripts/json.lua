-- Pure Lua 5.4 JSON encoder/decoder with explicit `json.null` and `json.object` support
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
    local out = {}
    for k, v in pairs(t) do
        if v ~= nil then
            local ks = tostring(k)
            out[#out + 1] = encode_string(ks) .. ":" .. encode_val(v, stack)
        end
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
        if v ~= v or v == math.huge or v == -math.huge then
            return "null"
        end
        if math.type and math.type(v) == "integer" then
            return string.format("%d", v)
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

local function skip_ws(str, idx)
    local _, next_i = str:find("^[ \t\r\n]*", idx)
    return (next_i or idx - 1) + 1
end

local parse_val

local function codepoint_to_utf8(n)
    if utf8 and utf8.char then
        return utf8.char(n)
    end
    if n < 0x80 then
        return string.char(n)
    elseif n < 0x800 then
        return string.char(0xC0 + (n >> 6), 0x80 + (n & 0x3F))
    elseif n < 0x10000 then
        return string.char(0xE0 + (n >> 12), 0x80 + ((n >> 6) & 0x3F), 0x80 + (n & 0x3F))
    else
        return string.char(
            0xF0 + (n >> 18),
            0x80 + ((n >> 12) & 0x3F),
            0x80 + ((n >> 6) & 0x3F),
            0x80 + (n & 0x3F)
        )
    end
end

local function parse_string(str, idx)
    idx = idx + 1 -- skip opening quote
    local parts = {}
    local start = idx
    local len = #str
    while idx <= len do
        local b = string.byte(str, idx)
        if b == 34 then -- '"'
            parts[#parts + 1] = str:sub(start, idx - 1)
            return table.concat(parts), idx + 1
        elseif b == 92 then -- '\'
            parts[#parts + 1] = str:sub(start, idx - 1)
            local esc = str:sub(idx + 1, idx + 1)
            if esc == '"' or esc == "\\" or esc == "/" then
                parts[#parts + 1] = esc
                idx = idx + 2
            elseif esc == "b" then
                parts[#parts + 1] = "\b"
                idx = idx + 2
            elseif esc == "f" then
                parts[#parts + 1] = "\f"
                idx = idx + 2
            elseif esc == "n" then
                parts[#parts + 1] = "\n"
                idx = idx + 2
            elseif esc == "r" then
                parts[#parts + 1] = "\r"
                idx = idx + 2
            elseif esc == "t" then
                parts[#parts + 1] = "\t"
                idx = idx + 2
            elseif esc == "u" then
                local hex = str:sub(idx + 2, idx + 5)
                local cp = tonumber(hex, 16)
                if not cp then
                    error("invalid unicode escape at " .. idx)
                end
                idx = idx + 6
                if cp >= 0xD800 and cp <= 0xDBFF and str:sub(idx, idx + 1) == "\\u" then
                    local low = tonumber(str:sub(idx + 2, idx + 5), 16)
                    if low and low >= 0xDC00 and low <= 0xDFFF then
                        cp = 0x10000 + ((cp - 0xD800) * 0x400) + (low - 0xDC00)
                        idx = idx + 6
                    end
                end
                parts[#parts + 1] = codepoint_to_utf8(cp)
            else
                error("invalid escape at " .. idx)
            end
            start = idx
        else
            idx = idx + 1
        end
    end
    error("unterminated JSON string")
end

local function parse_number(str, idx)
    local _, end_i = str:find("^-?%d+%.?%d*[eE]?[+-]?%d*", idx)
    if not end_i then
        error("invalid number at " .. idx)
    end
    local num = tonumber(str:sub(idx, end_i))
    if not num then
        error("invalid number at " .. idx)
    end
    return num, end_i + 1
end

local function parse_array(str, idx)
    idx = skip_ws(str, idx + 1)
    local res = {}
    if str:sub(idx, idx) == "]" then
        return res, idx + 1
    end
    local i = 1
    while true do
        local val
        val, idx = parse_val(str, idx)
        res[i] = val
        i = i + 1
        idx = skip_ws(str, idx)
        local ch = str:sub(idx, idx)
        if ch == "]" then
            return res, idx + 1
        elseif ch == "," then
            idx = skip_ws(str, idx + 1)
        else
            error("expected ',' or ']' at " .. idx)
        end
    end
end

local function parse_object(str, idx)
    idx = skip_ws(str, idx + 1)
    local res = {}
    if str:sub(idx, idx) == "}" then
        return res, idx + 1
    end
    while true do
        if str:sub(idx, idx) ~= '"' then
            error("expected string key at " .. idx)
        end
        local key
        key, idx = parse_string(str, idx)
        idx = skip_ws(str, idx)
        if str:sub(idx, idx) ~= ":" then
            error("expected ':' at " .. idx)
        end
        idx = skip_ws(str, idx + 1)
        local val
        val, idx = parse_val(str, idx)
        if val ~= json.null then
            res[key] = val
        end
        idx = skip_ws(str, idx)
        local ch = str:sub(idx, idx)
        if ch == "}" then
            return res, idx + 1
        elseif ch == "," then
            idx = skip_ws(str, idx + 1)
        else
            error("expected ',' or '}' at " .. idx)
        end
    end
end

parse_val = function(str, idx)
    idx = skip_ws(str, idx)
    local ch = str:sub(idx, idx)
    if ch == '"' then
        return parse_string(str, idx)
    elseif ch == "{" then
        return parse_object(str, idx)
    elseif ch == "[" then
        return parse_array(str, idx)
    elseif ch == "t" and str:sub(idx, idx + 3) == "true" then
        return true, idx + 4
    elseif ch == "f" and str:sub(idx, idx + 4) == "false" then
        return false, idx + 5
    elseif ch == "n" and str:sub(idx, idx + 3) == "null" then
        return json.null, idx + 4
    elseif ch == "-" or (ch >= "0" and ch <= "9") then
        return parse_number(str, idx)
    else
        error("unexpected character '" .. ch .. "' at " .. idx)
    end
end

function json.decode(str)
    if type(str) ~= "string" then
        error("expected string to decode")
    end
    local val, _ = parse_val(str, 1)
    return val
end

return json
