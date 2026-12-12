-- charmodel_jit.lua — charmodel.lua's model for LuaJIT (Lua 5.1 syntax), with the same interface:
--   load, encode, root, start, extend, score, scores, scored, extend_chain; extend2 and scores2 (with
--   opts.pair).
-- The arithmetic is charmodel.lua's, operation for operation: the kernel inputs are the same fixed-point
-- integers, and every sum of the weight kernels is an integer far below 2^53, which a double holds exactly
-- whatever the order of the additions; the float parts (norms, attention, epilogues, the n-gram gate) keep
-- charmodel.lua's order of operations. One difference: a state's keys and values are stored as float32 (half
-- the memory of the states), so the logits are close to charmodel.lua's, no longer bit-identical (they were
-- before 2026-11-14, with doubles; v13/luajit/same.lua compares them).
-- What differs is the form of the kernels: LuaJIT compiles loops, not charmodel.lua's long generated
-- straight-line functions (v13/luajit/bench.lua), so a weight matrix is kept by columns (row indices and
-- int8 values) and multiplied by a loop that skips zero inputs. A pair (extend2, scores2) runs the dense-input
-- matrices once for both states (each weight loaded once, used twice) instead of packing two states into one
-- 64-bit integer, which LuaJIT's numbers cannot hold.
-- The FFI is used for typed arrays only, no C function is called: the weights (uint16 rows and int8 values,
-- 3 bytes an entry where Lua tables take 16, so the matrices stay in the cache; CHARMODEL_TYPED=0 for tables),
-- the kernels' sums, the token table, reading the file's float32 / uint16 arrays, a state's n-gram vector
-- (float32, as charmodel.lua's string.pack "<f") and the n-gram hash (64-bit integers with wraparound).
-- opts.ngram_in_memory as in charmodel.lua; opts.cache is ignored (there are no generated kernels to cache).
local ffi = require("ffi")
local bit = require("bit")

local M = {}
local FORMAT = { name = "pinyinlm", version = "4" }
local READS = { ["2"] = true, ["3"] = true, ["4"] = true }
local EPS = 1e-5
local ROPE_BASE = 10000.0
local FONE = 2.0 ^ 24
M.FORMAT = FORMAT
M.jit = true
M.typed = os.getenv("CHARMODEL_TYPED") ~= "0" -- weights in FFI arrays (else Lua tables); set before load

local byte, char, sub, find, format = string.byte, string.char, string.sub, string.find, string.format
local concat = table.concat
local sqrt, ceil, min, exp, floor = math.sqrt, math.ceil, math.min, math.exp, math.floor

-- UTF-8 (Lua 5.1 has no utf8 library) ------------------------------------------------------------------
local function utf8char(cp)
  if cp < 0x80 then return char(cp) end
  if cp < 0x800 then return char(0xC0 + floor(cp / 64), 0x80 + cp % 64) end
  if cp < 0x10000 then return char(0xE0 + floor(cp / 4096), 0x80 + floor(cp / 64) % 64, 0x80 + cp % 64) end
  return char(0xF0 + floor(cp / 262144), 0x80 + floor(cp / 4096) % 64, 0x80 + floor(cp / 64) % 64, 0x80 + cp % 64)
end
-- code points of a string (invalid bytes are taken as themselves)
local function codepoints(s)
  local out, i, n = {}, 1, #s
  while i <= n do
    local c = byte(s, i)
    local cp, len
    if c < 0x80 then cp, len = c, 1
    elseif c >= 0xF0 then cp, len = c % 8, 4
    elseif c >= 0xE0 then cp, len = c % 16, 3
    elseif c >= 0xC0 then cp, len = c % 32, 2
    else cp, len = c, 1 end
    for k = 1, len - 1 do cp = cp * 64 + (byte(s, i + k) or 0x80) % 64 end
    out[#out + 1] = cp
    i = i + len
  end
  return out
end
M.codepoints, M.utf8char = codepoints, utf8char

-- The functions of Lua 5.4's utf8 library that sentence_maker.lua uses, with lutf8lib.c's semantics (strict
-- decoding aside: a lead byte decides the length, the continuation bytes are checked).
local function iscont(s, p) local b = byte(s, p); return b ~= nil and b >= 0x80 and b < 0xC0 end
local function decode(s, p) -- code point and length of the character at byte p, or nil
  local c = byte(s, p)
  if not c then return nil end
  local len = c < 0x80 and 1 or c >= 0xF8 and 0 or c >= 0xF0 and 4 or c >= 0xE0 and 3 or c >= 0xC0 and 2 or 0
  if len == 0 then return nil end
  local cp = len == 1 and c or c % (2 ^ (7 - len))
  for k = 1, len - 1 do
    if not iscont(s, p + k) then return nil end
    cp = cp * 64 + byte(s, p + k) % 64
  end
  return cp, len
end
local U = {}
function U.char(...)
  local t = { ... }
  for i = 1, #t do t[i] = utf8char(t[i]) end
  return concat(t)
end
function U.len(s, i, j)
  local p, last, n = i or 1, j or #s, 0
  while p <= last do
    local cp, len = decode(s, p)
    if not cp then return nil, p end
    p, n = p + len, n + 1
  end
  return n
end
function U.offset(s, n, i)
  local len = #s
  local posi = (i or (n >= 0 and 1 or len + 1)) - 1 -- 0-based, as in lutf8lib.c
  if n == 0 then
    while posi > 0 and iscont(s, posi + 1) do posi = posi - 1 end
    return posi + 1
  end
  if iscont(s, posi + 1) then error("initial position is a continuation byte", 2) end
  if n < 0 then
    while n < 0 and posi > 0 do
      repeat posi = posi - 1 until not (posi > 0 and iscont(s, posi + 1))
      n = n + 1
    end
  else
    n = n - 1
    while n > 0 and posi < len do
      repeat posi = posi + 1 until not iscont(s, posi + 1)
      n = n - 1
    end
  end
  if n == 0 then return posi + 1 end
  return nil
end
function U.codepoint(s, i)
  local cp = decode(s, i or 1)
  if not cp then error("invalid UTF-8 code", 2) end
  return cp
end
function U.codes(s)
  return function(_, p)
    p = p + 1
    while iscont(s, p) do p = p + 1 end
    if p > #s then return nil end
    local cp = decode(s, p)
    if not cp then error("invalid UTF-8 code", 2) end
    return p, cp
  end, s, 0
end
M.utf8 = U

-- Minimal JSON decoder (as charmodel.lua's) -------------------------------------------------------------
local function json_decode(s)
  local pos = 1
  local escapes = { ['"'] = '"', ["\\"] = "\\", ["/"] = "/", b = "\b", f = "\f", n = "\n", r = "\r", t = "\t" }
  local function fail(msg) error(format("JSON: %s at byte %d", msg, pos), 0) end
  local function skip() pos = find(s, "[^ \t\r\n]", pos) or #s + 1 end
  local function hex4(i)
    local h = sub(s, i, i + 3)
    if not h:match("^%x%x%x%x$") then fail("bad \\u escape") end
    return tonumber(h, 16)
  end
  local function str()
    local parts, i = {}, pos + 1
    while true do
      local j = find(s, '["\\]', i)
      if not j then fail("unterminated string") end
      parts[#parts + 1] = sub(s, i, j - 1)
      if byte(s, j) == 34 then
        pos = j + 1
        return concat(parts)
      end
      local c = sub(s, j + 1, j + 1)
      if c == "u" then
        local cp = hex4(j + 2)
        i = j + 6
        if cp >= 0xD800 and cp < 0xDC00 and sub(s, i, i + 1) == "\\u" then
          local lo = hex4(i + 2)
          if lo >= 0xDC00 and lo < 0xE000 then
            cp, i = 0x10000 + (cp - 0xD800) * 0x400 + (lo - 0xDC00), i + 6
          end
        end
        parts[#parts + 1] = utf8char(cp)
      else
        parts[#parts + 1] = escapes[c] or fail("bad escape")
        i = j + 2
      end
    end
  end
  local value
  function value()
    skip()
    local c = sub(s, pos, pos)
    if c == "{" then
      local t = {}
      pos = pos + 1
      skip()
      if sub(s, pos, pos) == "}" then pos = pos + 1; return t end
      while true do
        skip()
        if sub(s, pos, pos) ~= '"' then fail("expected a key") end
        local k = str()
        skip()
        if sub(s, pos, pos) ~= ":" then fail("expected ':'") end
        pos = pos + 1
        t[k] = value()
        skip()
        c = sub(s, pos, pos)
        pos = pos + 1
        if c == "}" then return t end
        if c ~= "," then fail("expected ',' or '}'") end
      end
    elseif c == "[" then
      local t, n = {}, 0
      pos = pos + 1
      skip()
      if sub(s, pos, pos) == "]" then pos = pos + 1; return t end
      while true do
        n = n + 1
        t[n] = value()
        skip()
        c = sub(s, pos, pos)
        pos = pos + 1
        if c == "]" then return t end
        if c ~= "," then fail("expected ',' or ']'") end
      end
    elseif c == '"' then
      return str()
    else
      local lit = s:match("^[%w%.%+%-]+", pos)
      if not lit then fail("unexpected character") end
      pos = pos + #lit
      if lit == "true" then return true elseif lit == "false" then return false elseif lit == "null" then return nil end
      return tonumber(lit) or fail("bad number")
    end
  end
  local v = value()
  skip()
  if pos <= #s then fail("trailing data") end
  return v
end

-- The safetensors container (as charmodel.lua's) ---------------------------------------------------------
local function read_container(path)
  local f, err = io.open(path, "rb")
  if not f then return nil, err end
  local head = f:read(8)
  if not head or #head < 8 then f:close(); return nil, path .. ": not a safetensors file" end
  local n = 0
  for i = 8, 1, -1 do n = n * 256 + byte(head, i) end
  local text = f:read(n)
  if not text or #text < n then f:close(); return nil, path .. ": truncated header" end
  local ok, h = pcall(json_decode, text)
  if not ok then f:close(); return nil, path .. ": " .. h end
  local base = 8 + n
  local c = { header = text, meta = h.__metadata__ or {}, file = f, base = base, size = f:seek("end") - base }
  function c.has(name) return h[name] ~= nil end
  function c.span(name, dtype, count)
    local t = h[name]
    if not t then error(path .. ": no tensor " .. name, 0) end
    local a, b = t.data_offsets[1], t.data_offsets[2]
    if dtype and t.dtype ~= dtype then error(format("%s: %s is %s, expected %s", path, name, t.dtype, dtype), 0) end
    local size = ({ I8 = 1, U8 = 1, U16 = 2, F32 = 4 })[t.dtype] or 1
    if count and (b - a) ~= count * size then error(format("%s: %s has the wrong size", path, name), 0) end
    if b > c.size then error(format("%s: %s lies beyond the end of the file", path, name), 0) end
    return base + a, b - a, t
  end
  function c.tensor(name, dtype, count)
    local at, len, t = c.span(name, dtype, count)
    if len == 0 then return "", t.dtype, t.shape end
    f:seek("set", at)
    local bytes = f:read(len)
    if not bytes or #bytes < len then error(format("%s: cannot read %s", path, name), 0) end
    return bytes, t.dtype, t.shape
  end
  return c
end

local function floats(bytes)
  local p, t = ffi.cast("const float*", bytes), {}
  for i = 1, #bytes / 4 do t[i] = p[i - 1] end
  return t
end
local function u16s(bytes)
  local p, t = ffi.cast("const uint16_t*", bytes), {}
  for i = 1, #bytes / 2 do t[i] = p[i - 1] end
  return t
end

-- Matrices ----------------------------------------------------------------------------------------------
-- A sparse int8 matrix (counts, gaps, values as in the file) kept by columns: cp[k]..cp[k+1]-1 index the
-- entries of input column k, ri (output row) and wv (int8 value), rows ascending within a column.
local function by_columns(rows, cols, counts, gaps, values)
  local percount = {}
  for k = 1, cols + 1 do percount[k] = 0 end
  local e = 0
  local entries = {} -- flat: row, col, value
  for r = 1, rows do
    local n, col = counts[r], -1
    for i = 1, n do
      col = col + byte(gaps, e + i) + 1
      local q = byte(values, e + i)
      if q ~= 0 then
        entries[#entries + 1] = r
        entries[#entries + 1] = col + 1
        entries[#entries + 1] = q < 128 and q or q - 256
        percount[col + 1] = percount[col + 1] + 1
      end
    end
    e = e + n
  end
  local cp, at = { 1 }, {}
  for k = 1, cols do cp[k + 1] = cp[k] + percount[k]; at[k] = cp[k] end
  local ri, wv = {}, {}
  if M.typed then -- 3 bytes an entry instead of 16: the matrices stay in the cache
    local nn = #entries / 3
    ri, wv = ffi.new(rows < 65536 and "uint16_t[?]" or "int32_t[?]", nn + 1), ffi.new("int8_t[?]", nn + 1)
  end
  for i = 1, #entries, 3 do
    local k = entries[i + 1]
    local j = at[k]
    ri[j], wv[j], at[k] = entries[i], entries[i + 2], j + 1
  end
  -- the flat table of entries (3 Lua numbers an entry) is garbage now; collected here, not after the whole load:
  -- left to the collector, the matrices' tables pile up and the load's peak is several times the model's heap
  -- (8x512 unpruned: 309 MB peak RSS for a 70 MB heap; 114 MB with this, no slower)
  entries, percount, at = nil, nil, nil
  collectgarbage()
  return { rows = rows, cols = cols, cp = cp, ri = ri, wv = wv }
end

-- y[1..rows] = W x (integers in doubles; exact)
-- (the sums go to a typed array of the matrix, then to y: stores into a typed array skip the table's checks)
local dtype = ffi.typeof("double[?]")
-- a vector a state keeps (x, q, h, its keys and values): a typed array of n doubles indexed 1..n. The garbage
-- collector does not walk its contents, as it walks a table's (librime-lua runs a full collection several times a
-- key, and the keys and values of thousands of states are most of the heap); the numbers are the same doubles.
local function vec(n) return dtype(n + 1) end
-- a state's keys and values (most of the memory of thousands of states, L * kv_heads * 2 * hd numbers each) are
-- float32, half of doubles: the user's choice for the LuaJIT runtime (2026-11-13), so its logits are no longer
-- bit-identical to charmodel.lua's (the attention reads keys and values rounded to float32)
local ftype = ffi.typeof("float[?]")
local function fvec(n) return ftype(n + 1) end
local function mv(K, x, y)
  local cp, ri, wv, rows = K.cp, K.ri, K.wv, K.rows
  local acc = K.acc
  if not acc then acc = dtype(rows + 1); K.acc = acc end
  for r = 1, rows do acc[r] = 0 end
  for k = 1, K.cols do
    local v = x[k]
    if v ~= 0 then
      for j = cp[k], cp[k + 1] - 1 do
        local r = ri[j]
        acc[r] = acc[r] + v * wv[j]
      end
    end
  end
  for r = 1, rows do y[r] = acc[r] end
end

-- Norms, as charmodel.lua's ------------------------------------------------------------------------------
local function layer_norm(x, out, g, b, d)
  local s = 0
  for k = 1, d do s = s + x[k] end
  local mu = s / d
  local v = 0
  for k = 1, d do
    local t = x[k] - mu
    v = v + t * t
  end
  local r = 1 / sqrt(v / d + EPS)
  for k = 1, d do out[k] = floor((x[k] - mu) * r * g[k] + b[k]) end
end

local function rms_norm(x, out, g, b, d)
  local v = 0
  for k = 1, d do
    local t = x[k]
    v = v + t * t
  end
  local r = 1 / sqrt(v / d + EPS)
  for k = 1, d do out[k] = floor(x[k] * r * g[k] + b[k]) end
end

local function norm_params(c, name, d)
  local g = floats(c.tensor(name .. ".weight", "F32", d))
  local b = c.has(name .. ".bias") and floats(c.tensor(name .. ".bias", "F32", d)) or {}
  for k = 1, d do g[k], b[k] = g[k] * FONE, (b[k] or 0) * FONE + 0.5 end
  return g, b
end

local function alibi_slopes(heads)
  local function pow2(n)
    local t = {}
    for i = 1, n do t[i] = 2.0 ^ (-8.0 * i / n) end
    return t
  end
  local n = 1
  while n * 2 <= heads do n = n * 2 end
  local out, extra = pow2(n), pow2(2 * n)
  for i = 1, heads - n do out[n + i] = extra[2 * i - 1] end
  return out
end

-- The model ---------------------------------------------------------------------------------------------
local Model = {}
Model.__index = Model
local State = {}
State.__index = State
M.Model, M.State = Model, State

local i64 = ffi.typeof("int64_t")

local function build(c, path, opts)
  local meta = c.meta
  if meta.format ~= FORMAT.name or not READS[meta.version] then
    error(format("%s: not a %s file of version 2 to 4", path, FORMAT.name), 0)
  end
  local cfg = json_decode(meta.config)
  cfg.pos, cfg.norm = cfg.pos or "absolute", cfg.norm or "layer"
  if cfg.bias == nil then cfg.bias = true end
  local vocab = json_decode(meta.vocab)
  local special = json_decode(meta.special_tokens)
  local d, L, H, ff = cfg.d, cfg.layers, cfg.heads, cfg.ff
  local G = cfg.kv_heads or H
  if not (d and L and H and ff and cfg.context and cfg.vocab) or d % H ~= 0 or H % G ~= 0 or #vocab ~= cfg.vocab
    or not (special.start and special.unknown) then
    error(path .. ": inconsistent config or vocabulary", 0)
  end
  local hd = d / H
  local m = setmetatable({
    layers = L, d = d, heads = H, kv_heads = G, ff = ff, context = cfg.context, vocab_size = cfg.vocab, hd = hd,
    start_token = special.start, unknown_token = special.unknown, special = special,
    self_normalized = meta.self_normalized == "true", meta = meta, path = path, cache_used = false,
  }, Model)
  local is_special = {}
  for _, id in pairs(special) do is_special[id] = true end
  m.index = {}
  for i, tok in ipairs(vocab) do
    local cps = codepoints(tok)
    if not is_special[i - 1] and #cps == 1 then m.index[cps[1]] = i - 1 end
  end
  m.tok_scale = floats(c.tensor("tokens.scale", "F32", cfg.vocab))
  m.position = cfg.pos
  if cfg.pos == "absolute" then
    local P = floats(c.tensor("positions", "F32", cfg.context * d))
    m.pos = {}
    for p = 1, cfg.context do
      local t = {}
      for k = 1, d do t[k] = P[(p - 1) * d + k] end
      m.pos[p] = t
    end
  elseif cfg.pos == "rope" then
    m.rope_inv, m.rope_cs = {}, {}
    for i = 1, hd / 2 do m.rope_inv[i] = ROPE_BASE ^ (-(2 * (i - 1)) / hd) end
  elseif cfg.pos ~= "alibi" then
    error(path .. ": unknown position kind " .. tostring(cfg.pos), 0)
  end
  m.norm, m.normf = cfg.norm, cfg.norm == "rms" and rms_norm or layer_norm
  m.final_g, m.final_b = norm_params(c, "norm", d)
  -- token table: int8 + 128 per byte, read through a pointer (m.tok keeps the string alive)
  local flip = {}
  for i = 0, 255 do flip[char(i)] = char(bit.bxor(i, 0x80)) end
  m.tok = (c.tensor("tokens", "I8", cfg.vocab * d):gsub(".", flip))
  m.tokp = ffi.cast("const uint8_t*", m.tok)
  local function matrix(prefix, rows, cols)
    local counts = u16s(c.tensor(prefix .. ".counts", "U16", rows))
    local K = by_columns(rows, cols, counts, c.tensor(prefix .. ".gaps", "U8"), c.tensor(prefix .. ".values", "I8"))
    K.scale = floats(c.tensor(prefix .. ".scale", "F32", rows))
    K.bias = c.has(prefix .. ".bias") and floats(c.tensor(prefix .. ".bias", "F32", rows)) or nil
    K.counts = counts
    -- epilogue constants as charmodel.lua's generated ones: scale / FONE
    K.S = {}
    for r = 1, rows do K.S[r] = K.scale[r] / FONE end
    return K
  end
  m.blocks = {}
  for l = 1, L do
    local p = "blocks." .. (l - 1) .. "."
    local blk = {}
    blk.g1, blk.b1 = norm_params(c, p .. "norm1", d)
    blk.g2, blk.b2 = norm_params(c, p .. "norm2", d)
    blk.attn_in = matrix(p .. "attn_in", d + 2 * G * hd, d)
    blk.attn_out = matrix(p .. "attn_out", d, d)
    blk.ff_in = matrix(p .. "ff_in", ff, d)
    blk.ff_out = matrix(p .. "ff_out", d, ff)
    blk.counts = { attn_in = blk.attn_in.counts, ff_in = blk.ff_in.counts }
    -- qkv epilogue constants: queries scaled by 1/sqrt(hd)
    local inv = 1 / sqrt(hd)
    local A = blk.attn_in
    A.Sq, A.Bq = {}, A.bias and {} or nil
    for r = 1, d do
      A.Sq[r] = A.S[r] * inv
      if A.bias then A.Bq[r] = A.bias[r] * inv end
    end
    m.blocks[l] = blk
  end
  m.slopes = cfg.pos == "alibi" and alibi_slopes(H) or {}
  local ngc = cfg.ngram
  if ngc then
    if ngc.kind ~= "engram" or meta.version ~= "4" or not (ngc.mult and ngc.sizes and ngc.bound) then
      error(path .. ": an n-gram table this runtime does not know", 0)
    end
    local w, cols = ngc.dim / ngc.heads, (ngc.n - 1) * ngc.dim
    local ng = { at = (ngc.layer or 1) + 1, n = ngc.n, heads = ngc.heads, width = w, cols = cols,
      bound = ngc.bound, mult = {}, primes = {}, offsets = {} }
    for i, v in ipairs(ngc.mult) do ng.mult[i] = i64(tonumber(v)) end
    local rows = 0
    for _, sizes in ipairs(ngc.sizes) do
      for _, size in ipairs(sizes) do
        ng.primes[#ng.primes + 1], ng.offsets[#ng.offsets + 1] = size, rows
        rows = rows + size
      end
    end
    if #ng.mult ~= ng.n or #ng.primes ~= (ng.n - 1) * ng.heads or ng.at > L then
      error(path .. ": inconsistent n-gram table", 0)
    end
    ng.scale = floats(c.tensor("ngram.table.scale", "F32", #ng.primes))
    ng.fixed = {}
    for i, v in ipairs(ng.scale) do ng.fixed[i] = v * FONE end
    ng.base = c.span("ngram.table", "I8", rows * w)
    if opts and opts.ngram_in_memory then
      ng.rows = c.tensor("ngram.table", "I8", rows * w)
    else
      ng.file = c.file
    end
    ng.value = matrix("ngram.value", d, cols)
    ng.key = matrix("ngram.key", d, cols)
    ng.counts = { ng.value.counts, ng.key.counts }
    ng.gk = floats(c.tensor("ngram.norm_key.weight", "F32", d))
    ng.gh = floats(c.tensor("ngram.norm_h.weight", "F32", d))
    ng.gv = floats(c.tensor("ngram.norm_v.weight", "F32", d))
    local taps = floats(c.tensor("ngram.conv", "F32", d * 4))
    ng.taps = { {}, {}, {}, {} }
    for r = 1, d do
      for k = 1, 4 do ng.taps[k][r] = taps[(r - 1) * 4 + k] end
    end
    ng.e, ng.y, ng.val, ng.key_v, ng.kept, ng.c = {}, {}, {}, {}, {}, {}
    m.ngram = ng
  end
  m.a, m.y, m.q, m.o, m.p, m.hb, m.anc, m.acc = {}, {}, {}, {}, {}, {}, {}, {}
  m.file = c.file
  return m
end

-- Pair-compatible arithmetic (charmodel.lua's opts.pair): per-matrix input scales 2^s ---------------------
local LANE = 2147483647
local S_ATTN_OUT = 15

local function lane_scale(bound, slack)
  local s = 24
  while s > 0 and 2.0 ^ s * bound + slack > LANE do s = s - 1 end
  return s
end

local function norm_scale(m, g, b, counts)
  local d = m.d
  local gmax, bsq = 0, 0
  for k = 1, d do
    local v = math.abs(g[k] / FONE)
    if v > gmax then gmax = v end
    local u = (b[k] - 0.5) / FONE
    bsq = bsq + u * u
  end
  local cmax = 0
  for _, n in ipairs(counts) do if n > cmax then cmax = n end end
  local bound = (gmax * sqrt(d) + sqrt(bsq)) * 127 * sqrt(cmax) * 1.0001
  local s = lane_scale(bound, 127 * cmax / 2 + 1)
  local f = 2.0 ^ s / FONE
  local gs, bs = {}, {}
  for k = 1, d do gs[k], bs[k] = g[k] * f, (b[k] - 0.5) * f + 0.5 end
  return s, gs, bs
end

function M.prepare_pair(m)
  for l = 1, m.layers do
    local blk = m.blocks[l]
    local pr = { rows_in = m.d + 2 * m.kv_heads * m.hd }
    local s1, s3
    s1, pr.g1, pr.b1 = norm_scale(m, blk.g1, blk.b1, blk.counts.attn_in)
    s3, pr.g2, pr.b2 = norm_scale(m, blk.g2, blk.b2, blk.counts.ff_in)
    pr.K1, pr.K2, pr.K3 = 2 ^ (24 - s1), 2 ^ (24 - S_ATTN_OUT), 2 ^ (24 - s3)
    blk.pr = pr
  end
  m.pair = true
  local ng = m.ngram
  if ng then
    local cmax = 0
    for _, counts in ipairs(ng.counts) do
      for _, n in ipairs(counts) do if n > cmax then cmax = n end end
    end
    ng.s = lane_scale(ng.bound * 127 * sqrt(cmax) * 1.0001, 127 * cmax / 2 + 1)
    ng.K = 2 ^ (24 - ng.s)
    for i, v in ipairs(ng.scale) do ng.fixed[i] = v * 2.0 ^ ng.s end
  end
end

function M.load(path, opts)
  local c, err = read_container(path)
  if not c then return nil, err end
  local ok, m = pcall(build, c, path, opts)
  if not ok then
    c.file:close()
    return nil, m
  end
  if opts and opts.pair then M.prepare_pair(m) end
  return m
end

function Model:encode(text)
  local ids, n, index, unk = {}, 0, self.index, self.unknown_token
  for _, cp in ipairs(codepoints(text)) do
    if cp >= 0xFF01 and cp <= 0xFF5E then cp = cp - 0xFEE0 elseif cp == 0x3000 then cp = 0x20 end
    n = n + 1
    ids[n] = index[cp] or unk
  end
  return ids
end

local function window(m, st)
  local n = st.depth < m.context and st.depth + 1 or m.context
  local anc, s = m.anc, st
  for j = n, 1, -1 do
    anc[j] = s
    s = s.parent
  end
  return anc, n
end

local function rope_tables(m, pos)
  local t = m.rope_cs[pos]
  if not t then
    local c, s, inv = {}, {}, m.rope_inv
    for i = 1, #inv do
      local a = pos * inv[i]
      c[i], s[i] = math.cos(a), math.sin(a)
    end
    t = { c, s }
    m.rope_cs[pos] = t
  end
  return t[1], t[2]
end

local function rotate(v, off, c, s)
  for i = 1, #c do
    local j = off + 2 * i
    local a, b = v[j - 1], v[j]
    v[j - 1], v[j] = a * c[i] - b * s[i], a * s[i] + b * c[i]
  end
end

-- epilogues (charmodel.lua's generated ones, as loops)
local function qkv(A, y, q, kv, base, d, G, hd)
  local Sq, Bq, S, B = A.Sq, A.Bq, A.S, A.bias
  if Bq then
    for r = 1, d do q[r] = y[r] * Sq[r] + Bq[r] end
  else
    for r = 1, d do q[r] = y[r] * Sq[r] end
  end
  for h = 1, G do
    local t = fvec(2 * hd) -- a state's key (1..hd) and value (hd+1..2hd) of this group
    local rk, rv = d + (h - 1) * hd, d + G * hd + (h - 1) * hd
    for k = 1, hd do
      local r, u = rk + k, rv + k
      if B then
        t[k], t[hd + k] = y[r] * S[r] + B[r], y[u] * S[u] + B[u]
      else
        t[k], t[hd + k] = y[r] * S[r], y[u] * S[u]
      end
    end
    kv[base + h] = t
  end
end

local function residual(K, y, x)
  local S, B = K.S, K.bias
  if B then
    for r = 1, K.rows do x[r] = x[r] + y[r] * S[r] + B[r] end
  else
    for r = 1, K.rows do x[r] = x[r] + y[r] * S[r] end
  end
end

local function relu2(K, y, h)
  local S, B = K.S, K.bias
  for r = 1, K.rows do
    local v
    if B then v = y[r] * S[r] + B[r] else v = y[r] * S[r] end
    if v > 0 then h[r] = floor(v * v * FONE + 0.5) else h[r] = 0 end
  end
end

-- one head's attention, as charmodel.lua's attention_source
local function attention(q, off, hd, slope, anc, n, li, p, o)
  local m = -math.huge
  for j = 1, n do
    local k = anc[j].kv[li]
    local s = q[off + 1] * k[1]
    for i = 2, hd do s = s + q[off + i] * k[i] end
    if slope then s = s + slope * (j - n) end
    p[j] = s
    if s > m then m = s end
  end
  local sum = 0
  for j = 1, n do
    local e = exp(p[j] - m)
    p[j] = e
    sum = sum + e
  end
  for i = 1, hd do o[off + i] = 0 end
  for j = 1, n do
    local w, v = p[j], anc[j].kv[li]
    for i = 1, hd do o[off + i] = o[off + i] + w * v[hd + i] end
  end
  local r = FONE / sum
  for i = 1, hd do o[off + i] = floor(o[off + i] * r + 0.5) end
end

local function attend(m, l, q, anc, n, o)
  local base, per, hd, slopes, p = (l - 1) * m.kv_heads, m.heads / m.kv_heads, m.hd, m.slopes, m.p
  for h = 1, m.heads do
    attention(q, (h - 1) * hd, hd, slopes[h], anc, n, base + floor((h - 1) / per) + 1, p, o)
  end
end

local function rope_state(m, l, st, q)
  if not m.rope_inv then return end
  local c, s = rope_tables(m, st.pos)
  local hd, kv, base = m.hd, st.kv, (l - 1) * m.kv_heads
  for h = 1, m.heads do rotate(q, (h - 1) * hd, c, s) end
  for g = 1, m.kv_heads do rotate(kv[base + g], 0, c, s) end
end

local function scale_rows(y, n, K)
  for r = 1, n do y[r] = y[r] * K end
end

-- first half of layer l (pair-compatible arithmetic when m.pair, else charmodel.lua's single one)
local function attention_in(m, blk, l, st, x, q)
  local a, y, pr = m.a, m.y, blk.pr
  if pr then m.normf(x, a, pr.g1, pr.b1, m.d) else m.normf(x, a, blk.g1, blk.b1, m.d) end
  mv(blk.attn_in, a, y)
  if pr then scale_rows(y, pr.rows_in, pr.K1) end
  qkv(blk.attn_in, y, q, st.kv, (l - 1) * m.kv_heads, m.d, m.kv_heads, m.hd)
  rope_state(m, l, st, q)
end

local function attention_out(m, blk, l, anc, n, x, q)
  local a, y, o, hb, pr, d = m.a, m.y, m.o, m.hb, blk.pr, m.d
  attend(m, l, q, anc, n, o)
  if pr then
    local K = pr.K2
    local half = floor(K / 2)
    for k = 1, d do a[k] = floor((o[k] + half) / K) end
    mv(blk.attn_out, a, y)
    scale_rows(y, d, K)
  else
    mv(blk.attn_out, o, y)
  end
  residual(blk.attn_out, y, x)
  if pr then m.normf(x, a, pr.g2, pr.b2, d) else m.normf(x, a, blk.g2, blk.b2, d) end
  mv(blk.ff_in, a, y)
  if pr then scale_rows(y, m.ff, pr.K3) end
  relu2(blk.ff_in, y, hb)
  mv(blk.ff_out, hb, y)
  residual(blk.ff_out, y, x)
end

-- The n-gram table ---------------------------------------------------------------------------------------
local function hash_mod(mix, p) -- mix (int64) modulo p, as Lua 5.4's integer %: in 0..p-1
  local r = tonumber(mix % p)
  if r < 0 then r = r + p end
  return r
end

local nvtype = ffi.typeof("float[?]")

local function ngram_lookup(ng, st, e, fixed)
  local mult, primes, offsets, w, heads = ng.mult, ng.primes, ng.offsets, ng.width, ng.heads
  local rows, file, base = ng.rows, ng.file, ng.base
  local mix = i64(st.token) * mult[1]
  local s, slot, at = st, 0, 0
  for j = 2, ng.n do
    s = s and s.parent
    mix = bit.bxor(mix, i64(s and s.token or 0) * mult[j])
    for _ = 1, heads do
      slot = slot + 1
      local o = (offsets[slot] + hash_mod(mix, primes[slot])) * w
      local b
      if rows then
        b = { byte(rows, o + 1, o + w) }
      else
        file:seek("set", base + o)
        b = { byte(file:read(w), 1, w) }
      end
      local f = fixed[slot]
      for k = 1, w do e[at + k] = floor((bit.bxor(b[k], 0x80) - 128) * f + 0.5) end
      at = at + w
    end
  end
end

local function ngram_finish(m, st, x, val, key)
  local ng, d = m.ngram, m.d
  local gk, gh, gv = ng.gk, ng.gh, ng.gv
  local sk, sx = 0, 0
  for k = 1, d do
    local a, b = key[k], x[k]
    sk, sx = sk + a * a, sx + b * b
  end
  local g = 0
  for k = 1, d do g = g + key[k] * gk[k] * x[k] * gh[k] end
  g = g / (sqrt(sk / d + EPS) * sqrt(sx / d + EPS) * sqrt(d))
  local a = g < 0 and -g or g
  a = sqrt(a < 1e-6 and 1e-6 or a)
  local gate = 1 / (1 + exp(g > 0 and -a or (g < 0 and a or 0)))
  local sv = 0
  for k = 1, d do
    local v = val[k] * gate
    val[k] = v
    sv = sv + v * v
  end
  local r = 1 / sqrt(sv / d + EPS)
  local c, taps = ng.c, ng.taps
  local t = taps[4]
  local nv = nvtype(d)
  for k = 1, d do
    local v = val[k] * r * gv[k]
    nv[k - 1] = v
    c[k] = v * t[k]
  end
  st.nv = nv
  local s = st
  for tap = 3, 1, -1 do
    for _ = 1, ng.n do s = s and s.parent end
    if not s then break end
    local old = s.nv
    t = taps[tap]
    for k = 1, d do c[k] = c[k] + old[k - 1] * t[k] end
  end
  for k = 1, d do
    local u = c[k]
    x[k] = x[k] + val[k] + u / (1 + exp(-u))
  end
end

local function ngram_add(m, st, x)
  local ng, d = m.ngram, m.d
  local e, y = ng.e, ng.y
  ngram_lookup(ng, st, e, ng.fixed)
  mv(ng.value, e, y)
  if ng.K then scale_rows(y, d, ng.K) end
  local S, val = ng.value.S, ng.val
  for r = 1, d do val[r] = y[r] * S[r] end
  mv(ng.key, e, y)
  if ng.K then scale_rows(y, d, ng.K) end
  S = ng.key.S
  local kv = ng.key_v
  for r = 1, d do kv[r] = y[r] * S[r] end
  ngram_finish(m, st, x, val, kv)
end

-- Steps --------------------------------------------------------------------------------------------------
local function forward(m, st)
  local d, L = m.d, m.layers
  local token = st.token
  local x = vec(d)
  local row = token * d
  local s = m.tok_scale[token + 1]
  local E = m.tokp
  if m.pos then
    local P = m.pos[st.pos + 1]
    for k = 1, d do x[k] = (E[row + k - 1] - 128) * s + P[k] end
  else
    for k = 1, d do x[k] = (E[row + k - 1] - 128) * s end
  end
  local anc, n = window(m, st)
  local q = m.q
  local at = m.ngram and m.ngram.at
  for l = 1, L - 1 do
    local blk = m.blocks[l]
    if l == at then ngram_add(m, st, x) end
    attention_in(m, blk, l, st, x, q)
    attention_out(m, blk, l, anc, n, x, q)
  end
  q = vec(m.d)
  if L == at then ngram_add(m, st, x) end
  attention_in(m, m.blocks[L], L, st, x, q)
  st.x, st.q = x, q
end

local function hidden(st)
  local m = st.model
  local x, L = st.x, m.layers
  local anc, n = window(m, st)
  attention_out(m, m.blocks[L], L, anc, n, x, st.q)
  local h = vec(m.d)
  m.normf(x, h, m.final_g, m.final_b, m.d)
  local sum = 0
  for k = 1, m.d do sum = sum + h[k] end
  st.h, st.hsum, st.x, st.q, st.cache = h, sum, nil, nil, {}
  return h
end

local function new_state(m, parent, token)
  local depth = parent and parent.depth + 1 or 0
  local st = setmetatable({ model = m, parent = parent, depth = depth, token = token, kv = {},
    pos = (depth < m.context or m.rope_inv) and depth or m.context - 1 }, State)
  forward(m, st)
  return st
end

function Model:root() return new_state(self, nil, self.start_token) end

function Model:start(ids)
  local st = self:root()
  for i = 1, #ids do st = st:extend(ids[i]) end
  return st
end

function State:extend(token) return new_state(self.model, self, token) end
function State:scored() return self.h ~= nil end

-- logit of token: (sum_k (stored byte) * h_k - 128 * sum h) * scale / FONE; the sum is exact
local function logit(m, h, hs, token)
  local E, d = m.tokp, m.d
  local o = token * d - 1
  local acc = 0
  for k = 1, d do acc = acc + E[o + k] * h[k] end
  return (acc - hs) * m.tok_scale[token + 1] / FONE
end

function State:score(token)
  local h = self.h or hidden(self)
  local v = self.cache[token]
  if v then return v end
  v = logit(self.model, h, 128 * self.hsum, token)
  self.cache[token] = v
  return v
end

function State:scores(tokens, out)
  out = out or {}
  local h = self.h or hidden(self)
  local cache, m, hs = self.cache, self.model, 128 * self.hsum
  for i = 1, #tokens do
    local t = tokens[i]
    local v = cache[t]
    if not v then
      v = logit(m, h, hs, t)
      cache[t] = v
    end
    out[i] = v
  end
  return out
end

-- Two states at once: the dense-input matrices (attn_in, attn_out, ff_in, the n-gram projections) run one pass
-- over their weights for both states, each weight loaded once and used twice; ff_out, whose inputs are mostly
-- zeros, runs once per state. The integers are those of single steps, so the results are the same.
M.pair_counts = { pairs = 0, fallbacks = 0 }
M.pair_shared = os.getenv("CHARMODEL_PAIR_SHARED") ~= "0" -- else a pair is two single steps

-- yA = W xA, yB = W xB in one pass
local function mv2(K, xA, xB, yA, yB)
  local cp, ri, wv, rows = K.cp, K.ri, K.wv, K.rows
  local acc, accB = K.acc, K.accB
  if not acc then acc = dtype(rows + 1); K.acc = acc end
  if not accB then accB = dtype(rows + 1); K.accB = accB end
  for r = 1, rows do acc[r] = 0; accB[r] = 0 end
  for k = 1, K.cols do
    local a, b = xA[k], xB[k]
    if a ~= 0 or b ~= 0 then
      for j = cp[k], cp[k + 1] - 1 do
        local r, w = ri[j], wv[j]
        acc[r] = acc[r] + a * w
        accB[r] = accB[r] + b * w
      end
    end
  end
  for r = 1, rows do yA[r] = acc[r]; yB[r] = accB[r] end
end

local function window_into(m, st, anc)
  local n = st.depth < m.context and st.depth + 1 or m.context
  local s = st
  for j = n, 1, -1 do
    anc[j] = s
    s = s.parent
  end
  return n
end

local function pair_scratch(m)
  local P = m.pair2
  if not P then
    P = { aA = {}, aB = {}, yA = {}, yB = {}, oA = {}, oB = {}, hA = {}, hB = {}, ancA = {}, ancB = {}, qA = {},
      qB = {}, eB = {}, valB = {}, keyB = {} }
    m.pair2 = P
  end
  return P
end

local function attention_in2(m, blk, l, sA, sB, xA, xB, qA, qB)
  local P, pr, d = m.pair2, blk.pr, m.d
  m.normf(xA, P.aA, pr.g1, pr.b1, d)
  m.normf(xB, P.aB, pr.g1, pr.b1, d)
  mv2(blk.attn_in, P.aA, P.aB, P.yA, P.yB)
  scale_rows(P.yA, pr.rows_in, pr.K1)
  scale_rows(P.yB, pr.rows_in, pr.K1)
  local base = (l - 1) * m.kv_heads
  qkv(blk.attn_in, P.yA, qA, sA.kv, base, d, m.kv_heads, m.hd)
  qkv(blk.attn_in, P.yB, qB, sB.kv, base, d, m.kv_heads, m.hd)
  rope_state(m, l, sA, qA)
  rope_state(m, l, sB, qB)
end

local function attention_out2(m, blk, l, nA, nB, xA, xB, qA, qB)
  local P, pr, d = m.pair2, blk.pr, m.d
  attend(m, l, qA, P.ancA, nA, P.oA)
  attend(m, l, qB, P.ancB, nB, P.oB)
  local K = pr.K2
  local half = floor(K / 2)
  local aA, aB, oA, oB = P.aA, P.aB, P.oA, P.oB
  for k = 1, d do
    aA[k] = floor((oA[k] + half) / K)
    aB[k] = floor((oB[k] + half) / K)
  end
  mv2(blk.attn_out, aA, aB, P.yA, P.yB)
  scale_rows(P.yA, d, K)
  scale_rows(P.yB, d, K)
  residual(blk.attn_out, P.yA, xA)
  residual(blk.attn_out, P.yB, xB)
  m.normf(xA, aA, pr.g2, pr.b2, d)
  m.normf(xB, aB, pr.g2, pr.b2, d)
  mv2(blk.ff_in, aA, aB, P.yA, P.yB)
  scale_rows(P.yA, m.ff, pr.K3)
  scale_rows(P.yB, m.ff, pr.K3)
  relu2(blk.ff_in, P.yA, P.hA)
  relu2(blk.ff_in, P.yB, P.hB)
  mv(blk.ff_out, P.hA, P.yA)
  residual(blk.ff_out, P.yA, xA)
  mv(blk.ff_out, P.hB, P.yA)
  residual(blk.ff_out, P.yA, xB)
end

local function ngram_add2(m, sA, sB, xA, xB)
  local ng, P, d = m.ngram, m.pair2, m.d
  local e, eB = ng.e, P.eB
  ngram_lookup(ng, sA, e, ng.fixed)
  ngram_lookup(ng, sB, eB, ng.fixed)
  local valA, valB, keyA, keyB = ng.val, P.valB, ng.key_v, P.keyB
  mv2(ng.value, e, eB, P.yA, P.yB)
  local S = ng.value.S
  for r = 1, d do
    valA[r] = P.yA[r] * ng.K * S[r]
    valB[r] = P.yB[r] * ng.K * S[r]
  end
  mv2(ng.key, e, eB, P.yA, P.yB)
  S = ng.key.S
  for r = 1, d do
    keyA[r] = P.yA[r] * ng.K * S[r]
    keyB[r] = P.yB[r] * ng.K * S[r]
  end
  ngram_finish(m, sA, xA, valA, keyA)
  ngram_finish(m, sB, xB, valB, keyB)
end

local function begin_state(m, parent, token, x)
  local depth = parent.depth + 1
  local st = setmetatable({ model = m, parent = parent, depth = depth, token = token, kv = {},
    pos = (depth < m.context or m.rope_inv) and depth or m.context - 1 }, State)
  local d, E = m.d, m.tokp
  local row = token * d
  local s = m.tok_scale[token + 1]
  if m.pos then
    local Pp = m.pos[st.pos + 1]
    for k = 1, d do x[k] = (E[row + k - 1] - 128) * s + Pp[k] end
  else
    for k = 1, d do x[k] = (E[row + k - 1] - 128) * s end
  end
  return st
end

-- The layers of the begun states a and b in one pass, layer by layer: b may be a's child, since a's keys and
-- values of a layer are made (attention_in2) before either attends over that layer (attention_out2).
local function run_pair(self, a, b, xA, xB)
  local P = pair_scratch(self)
  local nA, nB = window_into(self, a, P.ancA), window_into(self, b, P.ancB)
  local qA, qB = P.qA, P.qB
  local L, at = self.layers, self.ngram and self.ngram.at
  for l = 1, L - 1 do
    local blk = self.blocks[l]
    if l == at then ngram_add2(self, a, b, xA, xB) end
    attention_in2(self, blk, l, a, b, xA, xB, qA, qB)
    attention_out2(self, blk, l, nA, nB, xA, xB, qA, qB)
  end
  qA, qB = vec(self.d), vec(self.d)
  if L == at then ngram_add2(self, a, b, xA, xB) end
  attention_in2(self, self.blocks[L], L, a, b, xA, xB, qA, qB)
  a.x, a.q, b.x, b.q = xA, qA, xB, qB
  M.pair_counts.pairs = M.pair_counts.pairs + 1
  return a, b
end

function Model:extend2(sA, tA, sB, tB)
  assert(self.pair, "extend2 needs the model loaded with opts.pair")
  if not M.pair_shared then return sA:extend(tA), sB:extend(tB) end
  local xA, xB = vec(self.d), vec(self.d)
  return run_pair(self, begin_state(self, sA, tA, xA), begin_state(self, sB, tB, xB), xA, xB)
end

-- As charmodel.lua's: the states after st and ids[i], ..., after st and ids[i..j], into out[i..j]; returns
-- the last one (st when j < i). A state and its child go through one pass, as extend2 computes two states.
function Model:extend_chain(st, ids, i, j, out)
  out = out or {}
  local k = i
  if self.pair and M.pair_shared then
    while k < j do
      local xA, xB = vec(self.d), vec(self.d)
      local a = begin_state(self, st, ids[k], xA)
      local b = begin_state(self, a, ids[k + 1], xB)
      run_pair(self, a, b, xA, xB)
      out[k], out[k + 1], st, k = a, b, b, k + 2
    end
  end
  while k <= j do
    st = st:extend(ids[k])
    out[k], k = st, k + 1
  end
  return st
end

local function close(m, st)
  local h = vec(m.d)
  m.normf(st.x, h, m.final_g, m.final_b, m.d)
  local sum = 0
  for k = 1, m.d do sum = sum + h[k] end
  st.h, st.hsum, st.x, st.q, st.cache = h, sum, nil, nil, {}
end

function Model:scores2(a, tokensA, b, tokensB, outA, outB)
  assert(self.pair, "scores2 needs the model loaded with opts.pair")
  if M.pair_shared and not a.h and not b.h and a ~= b then
    local P = pair_scratch(self)
    local nA, nB = window_into(self, a, P.ancA), window_into(self, b, P.ancB)
    attention_out2(self, self.blocks[self.layers], self.layers, nA, nB, a.x, b.x, a.q, b.q)
    close(self, a)
    close(self, b)
  end
  return a:scores(tokensA, outA), b:scores(tokensB, outB)
end

return M
