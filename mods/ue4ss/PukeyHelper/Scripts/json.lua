-- Pure Lua 5.4 / LuaJIT JSON encoder & strict RFC-8259 decoder with deterministic
-- key ordering, finite-number sanitization, explicit `json.null`, and `json.object`
-- support so fixed-size arrays with nulls (e.g. `[null, "SOUL", null]`) and empty maps
-- (`{}`) round-trip cleanly with `serde_json`.

local json = {}

json.null = {}
json.object_mt = {}

function json.object(t)
    return setmetatable(t or {}, json.object_mt)
end

function json.is_object(v)
    return type(v) == "table" and getmetatable(v) == json.object_mt
end

function json.is_array(v)
    if type(v) ~= "table" or v == json.null or getmetatable(v) ~= nil then
        return false
    end
    local count = 0
    local max_idx = 0
    for k, _ in pairs(v) do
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
        if json.is_array(v) then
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

local decode_escape_map = {
    ['"'] = '"',
    ["\\"] = "\\",
    ["/"] = "/",
    b = "\b",
    f = "\f",
    n = "\n",
    r = "\r",
    t = "\t",
}

local function encode_utf8(cp)
    if cp < 0x80 then
        return string.char(cp)
    elseif cp < 0x800 then
        return string.char(
            0xC0 + math.floor(cp / 0x40),
            0x80 + (cp % 0x40)
        )
    elseif cp < 0x10000 then
        return string.char(
            0xE0 + math.floor(cp / 0x1000),
            0x80 + (math.floor(cp / 0x40) % 0x40),
            0x80 + (cp % 0x40)
        )
    else
        return string.char(
            0xF0 + math.floor(cp / 0x40000),
            0x80 + (math.floor(cp / 0x1000) % 0x40),
            0x80 + (math.floor(cp / 0x40) % 0x40),
            0x80 + (cp % 0x40)
        )
    end
end

local function is_cont(b)
    return b ~= nil and b >= 0x80 and b <= 0xBF
end

local function validate_utf8(str)
    local len = #str
    local i = 1
    while i <= len do
        local b1 = string.byte(str, i)
        if b1 <= 0x7F then
            i = i + 1
        elseif b1 >= 0xC2 and b1 <= 0xDF then
            local b2 = string.byte(str, i + 1)
            if not is_cont(b2) then
                error("invalid UTF-8 sequence at byte " .. i)
            end
            i = i + 2
        elseif b1 >= 0xE0 and b1 <= 0xEF then
            local b2, b3 = string.byte(str, i + 1, i + 2)
            if not is_cont(b2) or not is_cont(b3) then
                error("invalid UTF-8 sequence at byte " .. i)
            end
            if (b1 == 0xE0 and b2 < 0xA0) or (b1 == 0xED and b2 > 0x9F) then
                error("invalid UTF-8 sequence at byte " .. i)
            end
            i = i + 3
        elseif b1 >= 0xF0 and b1 <= 0xF4 then
            local b2, b3, b4 = string.byte(str, i + 1, i + 3)
            if not is_cont(b2) or not is_cont(b3) or not is_cont(b4) then
                error("invalid UTF-8 sequence at byte " .. i)
            end
            if (b1 == 0xF0 and b2 < 0x90) or (b1 == 0xF4 and b2 > 0x8F) then
                error("invalid UTF-8 sequence at byte " .. i)
            end
            i = i + 4
        else
            error("invalid UTF-8 byte at byte " .. i)
        end
    end
end

function json.decode(str)
    if type(str) ~= "string" then
        error("expected string for json.decode")
    end
    validate_utf8(str)
    local len = #str
    local pos = 1

    local function skip_ws()
        local _, e = str:find("^[ \t\r\n]+", pos)
        if e then
            pos = e + 1
        end
    end

    local function parse_hex4()
        if pos + 3 > len then
            error("incomplete unicode escape at position " .. pos)
        end
        local hex = str:sub(pos, pos + 3)
        if not hex:match("^%x%x%x%x$") then
            error("invalid unicode escape at position " .. pos)
        end
        pos = pos + 4
        return tonumber(hex, 16)
    end

    local function parse_string()
        pos = pos + 1 -- skip opening '"'
        local parts = {}
        while pos <= len do
            local found, _, ch = str:find('([%z\1-\31\\"])', pos)
            if not found then
                error("unterminated JSON string")
            end
            if found > pos then
                parts[#parts + 1] = str:sub(pos, found - 1)
            end
            if ch == '"' then
                pos = found + 1
                return table.concat(parts)
            end
            if string.byte(ch) < 32 then
                error("unescaped control character in JSON string at position " .. found)
            end
            pos = found + 1
            if pos > len then
                error("unterminated escape in JSON string")
            end
            local esc = str:sub(pos, pos)
            pos = pos + 1
            local mapped = decode_escape_map[esc]
            if mapped then
                parts[#parts + 1] = mapped
            elseif esc == "u" then
                local cp = parse_hex4()
                if cp >= 0xD800 and cp <= 0xDBFF then
                    if str:sub(pos, pos + 1) ~= "\\u" then
                        error("unpaired high surrogate at position " .. pos)
                    end
                    pos = pos + 2
                    local lo = parse_hex4()
                    if lo < 0xDC00 or lo > 0xDFFF then
                        error("invalid low surrogate at position " .. pos)
                    end
                    cp = 0x10000 + (cp - 0xD800) * 0x400 + (lo - 0xDC00)
                elseif cp >= 0xDC00 and cp <= 0xDFFF then
                    error("unpaired low surrogate at position " .. pos)
                end
                parts[#parts + 1] = encode_utf8(cp)
            else
                error("invalid escape sequence '\\" .. esc .. "' at position " .. (pos - 1))
            end
        end
        error("unterminated JSON string")
    end

    local function parse_number()
        local start = pos
        if str:sub(pos, pos) == "-" then
            pos = pos + 1
        end
        local ch = str:sub(pos, pos)
        if ch == "0" then
            pos = pos + 1
            if str:sub(pos, pos):match("^[0-9]$") then
                error("leading zero in JSON number at position " .. start)
            end
        elseif ch:match("^[1-9]$") then
            local _, e = str:find("^[0-9]+", pos)
            pos = e + 1
        else
            error("invalid JSON number at position " .. start)
        end
        if str:sub(pos, pos) == "." then
            pos = pos + 1
            local _, e = str:find("^[0-9]+", pos)
            if not e then
                error("invalid fraction in JSON number at position " .. pos)
            end
            pos = e + 1
        end
        if str:sub(pos, pos):match("^[eE]$") then
            pos = pos + 1
            if str:sub(pos, pos):match("^[+-]$") then
                pos = pos + 1
            end
            local _, e = str:find("^[0-9]+", pos)
            if not e then
                error("invalid exponent in JSON number at position " .. pos)
            end
            pos = e + 1
        end
        local num_str = str:sub(start, pos - 1)
        local val = tonumber(num_str)
        if type(val) ~= "number" or val ~= val or val == math.huge or val == -math.huge then
            error("non-finite JSON number: " .. num_str)
        end
        return val
    end

    local parse_value

    local function parse_array(depth)
        if depth > 512 then
            error("JSON nesting depth exceeded")
        end
        pos = pos + 1 -- skip '['
        skip_ws()
        local arr = {}
        if str:sub(pos, pos) == "]" then
            pos = pos + 1
            return arr
        end
        while true do
            arr[#arr + 1] = parse_value(depth + 1)
            skip_ws()
            local ch = str:sub(pos, pos)
            if ch == "]" then
                pos = pos + 1
                return arr
            end
            if ch ~= "," then
                error("expected ',' or ']' in JSON array at position " .. pos)
            end
            pos = pos + 1
            skip_ws()
        end
    end

    local function parse_object(depth)
        if depth > 512 then
            error("JSON nesting depth exceeded")
        end
        pos = pos + 1 -- skip '{'
        skip_ws()
        local obj = json.object()
        if str:sub(pos, pos) == "}" then
            pos = pos + 1
            return obj
        end
        while true do
            if str:sub(pos, pos) ~= '"' then
                error("expected string key in JSON object at position " .. pos)
            end
            local key = parse_string()
            skip_ws()
            if str:sub(pos, pos) ~= ":" then
                error("expected ':' in JSON object at position " .. pos)
            end
            pos = pos + 1
            skip_ws()
            obj[key] = parse_value(depth + 1)
            skip_ws()
            local ch = str:sub(pos, pos)
            if ch == "}" then
                pos = pos + 1
                return obj
            end
            if ch ~= "," then
                error("expected ',' or '}' in JSON object at position " .. pos)
            end
            pos = pos + 1
            skip_ws()
        end
    end

    parse_value = function(depth)
        skip_ws()
        if pos > len then
            error("unexpected end of JSON input")
        end
        local ch = str:sub(pos, pos)
        if ch == '"' then
            return parse_string()
        elseif ch == "{" then
            return parse_object(depth)
        elseif ch == "[" then
            return parse_array(depth)
        elseif ch == "t" then
            if str:sub(pos, pos + 3) == "true" then
                pos = pos + 4
                return true
            end
            error("invalid JSON literal at position " .. pos)
        elseif ch == "f" then
            if str:sub(pos, pos + 4) == "false" then
                pos = pos + 5
                return false
            end
            error("invalid JSON literal at position " .. pos)
        elseif ch == "n" then
            if str:sub(pos, pos + 3) == "null" then
                pos = pos + 4
                return json.null
            end
            error("invalid JSON literal at position " .. pos)
        elseif ch == "-" or ch:match("^[0-9]$") then
            return parse_number()
        else
            error("unexpected character '" .. ch .. "' in JSON at position " .. pos)
        end
    end

    local val = parse_value(0)
    skip_ws()
    if pos <= len then
        error("unexpected trailing content in JSON at position " .. pos)
    end
    return val
end

return json
