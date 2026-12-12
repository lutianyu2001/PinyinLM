-- charmodel.lua — runs the exported character language model (lm/export.py; file layout in lm/lmfile.py)
-- in plain Lua 5.4, one token at a time, with a key/value cache shared along a tree of states.
--
--   local charmodel = require("charmodel")
--   local model = assert(charmodel.load(path, { cache = path .. ".cache" }))
--   local ids = model:encode(text)      -- token ids (unknown characters -> model.unknown_token)
--   local s = model:start(ids)          -- state after the start token and ids (model:root(): start token only)
--   local t = s:extend(id)              -- a child state; s is unchanged and can be extended again
--   s:score(id), s:scores(ids [, out])  -- raw logits of tokens after s (cached per state)
--   s:scored()                          -- whether s has been scored (its last layer has run)
--
-- With opts.pair (see "Two states at once" at the end), also
--   local a, b = model:extend2(s, id, t, id2)   -- s:extend(id) and t:extend(id2) in one pass
--   model:extend_chain(s, ids, i, j [, out])     -- s:extend(ids[i]):extend(ids[i + 1])... up to ids[j], a
--                                                  -- state and its child in one pass; out[i..j] the states
--   model:scores2(a, ids, b, ids2 [, outA, outB]) -- a:scores(ids), b:scores(ids2); the rest of both
--                                                  -- last layers in one pass
-- bit-identical to the single calls of the same model.
--
-- A state holds only its own keys and values (kv[(layer - 1) * kv_heads + group] = {key..., value...}) and a
-- link to its parent; attention reads them along the parent links, over the last `model.context` states.
-- Grouped-query attention (config kv_heads < heads; Ainslie et al. 2023): query head h reads key/value group
-- (h - 1) // (heads / kv_heads) + 1, so a state stores kv_heads keys and values per layer instead of heads.
-- Positions (config pos, see lm/model.py): "absolute", learned embeddings of state.depth (tokens since the
-- start token), capped at context - 1; "rope", query and keys rotated by state.depth; "alibi", each score
-- minus the head's slope times the distance. Norms: LayerNorm or RMSNorm (config norm); biases are
-- optional (config bias). Extending runs the new
-- token up to the last layer's keys and values; the rest of the last layer runs when the state is first
-- scored (many states never are: contexts, trunks computed ahead).
--
-- Kernels. The block matrices are sparse int8 (one scale per row). For each one the loader generates Lua
-- code with the weights as integer constants:
--   * dense inputs (attn_in, attn_out, ff_in): per chunk of up to CHUNK inputs a function that loads them
--     into locals and computes y[r] = sum of x_k * q_rk over the row's entries in the chunk, as one
--     expression per row (2 VM instructions per weight: MULK with the int8 constant, ADD);
--   * ff_out, whose input (squared ReLU) is mostly exact zeros: per chunk of up to CHUNK outputs a function
--     with the outputs in locals that walks the inputs and skips the zero ones;
--   * a separate epilogue per matrix applies scale and bias (and the residual, the ReLU^2, or the split
--     into the query and the per-head key/value tables).
-- A character n-gram table (config ngram, lm/model.py's "engram"; file version 4) adds a vector to the hidden
-- state before one of the blocks: rows of hash tables looked up by the state's last n tokens (read from the
-- model file at each lookup unless opts.ngram_in_memory: the table is most of such a file and a state reads
-- a few hundred bytes of it), projected by two matrices with kernels like the dense-input ones, gated by the
-- hidden state, plus a convolution over what the states n, 2n and 3n tokens back kept (state.nv, float32).
-- Kernel inputs are fixed-point integers, round(x * 2^24), so that every multiply and add takes the VM's
-- integer path (about 30% faster than floats). Only int8 values reach the constant table of a weight
-- kernel (at most 254 distinct, so every multiply is a MULK); scales and biases live in the epilogues.
-- Kernels are compiled, stripped of debug info (string.dump) and, with opts.cache, stored in a cache file
-- that later loads read instead of generating them.

local M = {}

local FORMAT = { name = "pinyinlm", version = "4" } -- the file format this runtime writes about (lm/lmfile.py)
-- versions it reads (2: absolute, LayerNorm, biases; 4: with an n-gram table)
local READS = { ["2"] = true, ["3"] = true, ["4"] = true }
local CODEGEN = "2"                                   -- version of the generated kernels (cache key)
local CHUNK = 192                                     -- inputs/outputs held in locals per kernel (< 200)
local DOT_CHUNK = 90                                  -- dims per logit kernel (two sets of locals)
local EPS = 1e-5                                      -- norm epsilon
local ROPE_BASE = 10000.0                             -- rotary embeddings: theta_i = ROPE_BASE^(-2i / head size)
local FONE = 2.0 ^ 24                                 -- fixed point: weight kernels take integers round(x * FONE)
M.FORMAT = FORMAT

local byte, char, sub, find, unpack, rep, format = string.byte, string.char, string.sub, string.find,
  string.unpack, string.rep, string.format
local pack = string.pack
local concat = table.concat
local sqrt, ceil, min, exp = math.sqrt, math.ceil, math.min, math.exp

-- Minimal JSON decoder (objects, arrays, strings with escapes, numbers, literals).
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
        parts[#parts + 1] = utf8.char(cp)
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

-- The safetensors container: header JSON text, its __metadata__, and tensor(name) -> raw bytes, dtype, shape.
-- The file stays open (c.file) and a tensor is read when asked for: some are wanted long after the load (a
-- matrix whose kernels came from the cache, the rows of an n-gram table), most never again.
local function read_container(path)
  local f, err = io.open(path, "rb")
  if not f then return nil, err end
  local head = f:read(8)
  if not head or #head < 8 then f:close(); return nil, path .. ": not a safetensors file" end
  local n = unpack("<I8", head)
  local text = f:read(n)
  if not text or #text < n then f:close(); return nil, path .. ": truncated header" end
  local ok, h = pcall(json_decode, text)
  if not ok then f:close(); return nil, path .. ": " .. h end
  local base = 8 + n -- where the tensors start
  local c = { header = text, meta = h.__metadata__ or {}, file = f, base = base, size = f:seek("end") - base }
  function c.has(name) return h[name] ~= nil end
  -- byte offset in the file and length of a tensor, after the same checks as tensor()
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

-- Little-endian arrays out of raw bytes, into Lua tables.
local function unpack_all(code, size, bytes)
  local t, n = {}, #bytes // size
  local i = 0
  while i < n do
    local k = min(128, n - i)
    local vals = { unpack("<" .. rep(code, k), bytes, i * size + 1) }
    table.move(vals, 1, k, i + 1, t)
    i = i + k
  end
  return t
end
local function floats(bytes) return unpack_all("f", 4, bytes) end

local function num(v) return format("%.17g", v) end
local function plus(v) return v and "+" .. num(v) or "" end -- "+bias", or nothing without biases

-- Kernel sources --------------------------------------------------------------------------------------

-- A sparse matrix: rows, cols, counts (table), gaps and values (raw bytes), scale and bias (tables).
-- Calls fn(r, cols, vals, n) for each row with its nonzero entries (0-based columns, int8 values).
local function each_row(mat, fn)
  local gaps, values, counts = mat.gaps, mat.values, mat.counts
  local e = 0
  local cols, vals = {}, {}
  for r = 1, mat.rows do
    local n, k, col = counts[r], 0, -1
    if n > 0 then
      local g = { byte(gaps, e + 1, e + n) }
      local v = { byte(values, e + 1, e + n) }
      for i = 1, n do
        col = col + g[i] + 1
        local q = v[i]
        if q ~= 0 then
          k = k + 1
          cols[k], vals[k] = col, q < 128 and q or q - 256
        end
      end
    end
    e = e + n
    fn(r, cols, vals, k)
  end
end

local function locals(prefix, n, values)
  local names = {}
  for i = 1, n do names[i] = prefix .. i end
  return "local " .. concat(names, ",") .. "=" .. concat(values, ",") .. "\n"
end

-- Dense-input kernels: one source per chunk of input columns; chunk c computes y[r] (c == 1) or adds to it.
local function row_sources(mat)
  local nchunk = ceil(mat.cols / CHUNK)
  local size = ceil(mat.cols / nchunk)
  local bufs = {}
  for c = 1, nchunk do
    local c0, c1 = (c - 1) * size, min(c * size, mat.cols)
    local loads = {}
    for k = c0 + 1, c1 do loads[#loads + 1] = "x[" .. k .. "]" end
    bufs[c] = { "return function(x,y)\n", locals("a", c1 - c0, loads) }
  end
  local terms = {}
  each_row(mat, function(r, cols, vals, n)
    local i = 1
    for c = 1, nchunk do
      local c0, c1 = (c - 1) * size, min(c * size, mat.cols)
      local t = 0
      while i <= n and cols[i] < c1 do
        t = t + 1
        terms[t] = "a" .. (cols[i] - c0 + 1) .. "*" .. vals[i]
        i = i + 1
      end
      local buf = bufs[c]
      if c == 1 then
        buf[#buf + 1] = "y[" .. r .. "]=" .. (t > 0 and concat(terms, "+", 1, t) or "0") .. "\n"
      elseif t > 0 then
        buf[#buf + 1] = "y[" .. r .. "]=y[" .. r .. "]+" .. concat(terms, "+", 1, t) .. "\n"
      end
    end
  end)
  local out = {}
  for c = 1, nchunk do
    bufs[c][#bufs[c] + 1] = "end\n"
    out[c] = concat(bufs[c])
  end
  return out
end

-- Sparse-input kernels (ff_out): one source per chunk of output rows, outputs in locals, zero inputs
-- skipped; ends with x[r] = x[r] + out_r * scale + bias (the residual).
local function column_sources(mat)
  local percol = {} -- column -> list of row * 256 + (value + 128), rows ascending
  for k = 1, mat.cols do percol[k] = {} end
  each_row(mat, function(r, cols, vals, n)
    for i = 1, n do
      local l = percol[cols[i] + 1]
      l[#l + 1] = r * 256 + vals[i] + 128
    end
  end)
  local nchunk = ceil(mat.rows / CHUNK)
  local size = ceil(mat.rows / nchunk)
  local out = {}
  local at = {} -- per column: next entry
  for k = 1, mat.cols do at[k] = 1 end
  for c = 1, nchunk do
    local r0, r1 = (c - 1) * size, min(c * size, mat.rows)
    local zeros = {}
    for i = 1, r1 - r0 do zeros[i] = "0" end
    local buf = { "return function(h,x)\n", locals("o", r1 - r0, zeros), "local v\n" }
    for k = 1, mat.cols do
      local l, i = percol[k], at[k]
      if i <= #l and l[i] // 256 <= r1 then
        buf[#buf + 1] = "v=h[" .. k .. "] if v~=0 then\n"
        while i <= #l and l[i] // 256 <= r1 do
          local o = "o" .. (l[i] // 256 - r0)
          buf[#buf + 1] = o .. "=" .. o .. "+v*" .. (l[i] % 256 - 128) .. "\n"
          i = i + 1
        end
        buf[#buf + 1] = "end\n"
        at[k] = i
      end
    end
    for r = r0 + 1, r1 do
      buf[#buf + 1] = format("x[%d]=x[%d]+o%d*%s%s\n", r, r, r - r0, num(mat.scale[r] / FONE),
        plus(mat.bias and mat.bias[r]))
    end
    buf[#buf + 1] = "end\n"
    out[c] = concat(buf)
  end
  return out
end

-- Epilogue of attn_in: q[r] (scaled by 1/sqrt(head size)) and, per key/value group, a new table of its key
-- (1..hd) and value (hd+1..2hd) stored at kv[base + group]. Rows: queries (d), keys (groups * hd), values.
local function qkv_source(mat, d, heads, groups)
  local hd = d // heads
  local inv = 1 / sqrt(hd)
  local S, B = {}, mat.bias
  for r = 1, mat.rows do S[r] = mat.scale[r] / FONE end
  local buf = { "return function(y,q,kv,base)\n" }
  for r = 1, d do buf[#buf + 1] = format("q[%d]=y[%d]*%s%s\n", r, r, num(S[r] * inv), plus(B and B[r] * inv)) end
  for h = 1, groups do
    local items = {}
    for _, r0 in ipairs({ d + (h - 1) * hd, d + groups * hd + (h - 1) * hd }) do
      for i = 1, hd do
        local r = r0 + i
        items[#items + 1] = format("y[%d]*%s%s", r, num(S[r]), plus(B and B[r]))
      end
    end
    buf[#buf + 1] = "kv[base+" .. h .. "]={" .. concat(items, ",\n") .. "}\n"
  end
  buf[#buf + 1] = "end\n"
  return concat(buf)
end

-- Epilogue of attn_out: x[r] = x[r] + y[r] * scale + bias.
local function residual_source(mat)
  local buf = { "return function(y,x)\n" }
  for r = 1, mat.rows do
    buf[#buf + 1] = format("x[%d]=x[%d]+y[%d]*%s%s\n", r, r, r, num(mat.scale[r] / FONE),
      plus(mat.bias and mat.bias[r]))
  end
  buf[#buf + 1] = "end\n"
  return concat(buf)
end

-- Epilogue of ff_in: h[r] = relu(y[r] * scale + bias)^2 in fixed point, exactly 0 when not positive.
local function relu2_source(mat)
  local buf = { "return function(y,h)\nlocal v\n" }
  for r = 1, mat.rows do
    buf[#buf + 1] = format("v=y[%d]*%s%s if v>0 then h[%d]=(v*v*%s+0.5)//1|0 else h[%d]=0 end\n", r,
      num(mat.scale[r] / FONE), plus(mat.bias and mat.bias[r]), r, num(FONE), r)
  end
  buf[#buf + 1] = "end\n"
  return concat(buf)
end

-- Epilogue of an n-gram projection: o[r] = y[r] * scale, a plain number.
local function scaled_source(mat)
  local buf = { "return function(y,o)\n" }
  for r = 1, mat.rows do buf[#buf + 1] = format("o[%d]=y[%d]*%s\n", r, r, num(mat.scale[r] / FONE)) end
  buf[#buf + 1] = "end\n"
  return concat(buf)
end

-- Attention of one head (query q[off+1..off+hd]) over the window anc[1..n] (oldest first, the new state
-- last): kv[li] of each state holds that head's key and value. Writes the head's output to o[off+i], in
-- fixed point. With an ALiBi slope, the score of anc[j] is lowered by slope * (n - j).
local function attention_source(off, hd, slope)
  local qv, zeros, dot, acc, out = {}, {}, {}, {}, {}
  for i = 1, hd do
    qv[i], zeros[i] = "q[" .. (off + i) .. "]", "0"
    dot[i] = "q" .. i .. "*k[" .. i .. "]"
    acc[i] = "o" .. i .. "=o" .. i .. "+w*v[" .. (hd + i) .. "]"
    out[i] = "o[" .. (off + i) .. "]=(o" .. i .. "*r+0.5)//1|0"
  end
  return "local exp,huge=math.exp,math.huge\nreturn function(q,anc,n,li,p,o)\nlocal m=-huge\ndo\n"
    .. locals("q", hd, qv)
    .. "for j=1,n do local k=anc[j].kv[li] local s=" .. concat(dot, "+")
    .. (slope and "+" .. num(slope) .. "*(j-n)" or "") .. " p[j]=s if s>m then m=s end end\n"
    .. "end\nlocal sum=0\nfor j=1,n do local e=exp(p[j]-m) p[j]=e sum=sum+e end\n"
    .. locals("o", hd, zeros)
    .. "for j=1,n do local w,v=p[j],anc[j].kv[li]\n" .. concat(acc, "\n") .. "\nend\n"
    .. "local r=" .. num(FONE) .. "/sum\n" .. concat(out, "\n") .. "\nend\n"
end

-- Logits, dims c0+1..c1: acc[i] (=|+=) sum of h_k (fixed point) * stored byte (int8 + 128) of the token
-- row at byte offset offs[i] in the token table E.
local function dot_source(c0, c1, first)
  local hv, bn, terms = {}, {}, {}
  for k = 1, c1 - c0 do
    hv[k] = "h[" .. (c0 + k) .. "]"
    bn[k] = "b" .. k
    terms[k] = "b" .. k .. "*h" .. k
  end
  return "local byte=string.byte\nreturn function(h,E,offs,n,acc)\n" .. locals("h", c1 - c0, hv)
    .. "for i=1,n do local o=offs[i]\nlocal " .. concat(bn, ",") .. "=byte(E,o+" .. (c0 + 1) .. ",o+" .. c1 .. ")\n"
    .. (first and "acc[i]=" or "acc[i]=acc[i]+") .. concat(terms, "+") .. "\nend\nend\n"
end

-- Cache file ------------------------------------------------------------------------------------------
-- A sequence of string.pack("<s4s4", name, bytes) records; the first is ("fingerprint", ...).

local function fingerprint(c)
  local parts = { FORMAT.name, tostring(c.meta.version), CODEGEN, _VERSION, pack("<j", c.size), c.header }
  for at = 0, c.size - 1, 65536 do -- 16 bytes of every 64 KiB of the tensors
    c.file:seek("set", c.base + at)
    parts[#parts + 1] = c.file:read(16) or ""
  end
  return concat(parts, "\0")
end

local function read_record(f)
  local h = f:read(4)
  if not h or #h < 4 then return nil end
  local name = f:read((unpack("<I4", h)))
  h = f:read(4)
  if not name or not h or #h < 4 then return nil end
  local n = unpack("<I4", h)
  local body = n > 0 and f:read(n) or ""
  if not body or #body < n then return nil end
  return name, body
end

local function open_cache(path, fp)
  local f = io.open(path, "rb")
  if not f then return nil end
  local name, body = read_record(f)
  if name ~= "fingerprint" or body ~= fp then f:close(); return nil end
  return f
end

-- The model -------------------------------------------------------------------------------------------

local Model = {}
Model.__index = Model
local State = {}
State.__index = State
M.Model, M.State = Model, State

-- LayerNorm of x into out, in fixed point: g and b are the weight * FONE and the bias * FONE + 0.5.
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
  for k = 1, d do out[k] = ((x[k] - mu) * r * g[k] + b[k]) // 1 | 0 end
end

-- RMSNorm (no mean, no bias), same arguments; b[k] is 0.5 (rounding).
local function rms_norm(x, out, g, b, d)
  local v = 0
  for k = 1, d do
    local t = x[k]
    v = v + t * t
  end
  local r = 1 / sqrt(v / d + EPS)
  for k = 1, d do out[k] = (x[k] * r * g[k] + b[k]) // 1 | 0 end
end

local function norm_params(c, name, d)
  local g = floats(c.tensor(name .. ".weight", "F32", d))
  local b = c.has(name .. ".bias") and floats(c.tensor(name .. ".bias", "F32", d)) or {}
  for k = 1, d do g[k], b[k] = g[k] * FONE, (b[k] or 0) * FONE + 0.5 end
  return g, b
end

-- ALiBi slopes (Press et al. 2022), as lm/model.py alibi_slopes.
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

-- The model of container c. With cache_in (an open cache file that matches c), kernels and the token
-- table are read from it; else they are generated and, with cache_out, written to it.
local function build(c, path, cache_in, cache_out, opts)
  local meta = c.meta
  if meta.format ~= FORMAT.name or not READS[meta.version] then
    error(format("%s: not a %s file of version 2 to 4 (format %s, version %s)", path, FORMAT.name,
      tostring(meta.format), tostring(meta.version)), 0)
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
  local m = setmetatable({
    layers = L, d = d, heads = H, kv_heads = G, ff = ff, context = cfg.context, vocab_size = cfg.vocab,
    start_token = special.start, unknown_token = special.unknown, special = special,
    self_normalized = meta.self_normalized == "true", meta = meta, path = path, cache_used = cache_in ~= nil,
  }, Model)
  -- vocabulary: code point -> id for single-character tokens (special tokens excluded)
  local is_special = {}
  for _, id in pairs(special) do is_special[id] = true end
  m.index = {}
  for i, tok in ipairs(vocab) do
    if not is_special[i - 1] and utf8.len(tok) == 1 then m.index[utf8.codepoint(tok)] = i - 1 end
  end
  m.tok_scale = floats(c.tensor("tokens.scale", "F32", cfg.vocab))
  m.position = cfg.pos
  if cfg.pos == "absolute" then
    local P = floats(c.tensor("positions", "F32", cfg.context * d))
    m.pos = {}
    for p = 1, cfg.context do m.pos[p] = table.move(P, (p - 1) * d + 1, p * d, 1, {}) end
  elseif cfg.pos == "rope" then
    local hd = d // H
    m.rope_inv, m.rope_cs = {}, {}
    for i = 1, hd // 2 do m.rope_inv[i] = ROPE_BASE ^ (-(2 * (i - 1)) / hd) end
  elseif cfg.pos ~= "alibi" then
    error(path .. ": unknown position kind " .. tostring(cfg.pos), 0)
  end
  m.norm, m.normf = cfg.norm, cfg.norm == "rms" and rms_norm or layer_norm
  m.final_g, m.final_b = norm_params(c, "norm", d)

  local function damaged() error("kernel cache does not match", 0) end
  local function record(name, make) -- a cached blob, or make() (also written to the cache)
    if cache_in then
      local n, body = read_record(cache_in)
      if n ~= name then damaged() end
      return body
    end
    local body = make()
    if cache_out then cache_out:write(string.pack("<s4s4", name, body)) end
    return body
  end
  local function kernel(name, source)
    local bin = record(name, function() return string.dump(assert(load(source(), "=" .. name, "t")), true) end)
    local main = load(bin, "=" .. name, "b")
    if not main then damaged() end
    return main()
  end
  -- token table with each int8 stored + 128 (logits subtract 128 * the sum of the hidden vector)
  m.tok = record("tokens", function()
    local flip = {}
    for i = 0, 255 do flip[char(i)] = char(i ~ 0x80) end
    return (c.tensor("tokens", "I8", cfg.vocab * d):gsub(".", flip))
  end)
  local function matrix(prefix, rows, cols, kind) -- the tensors are read only when a kernel is generated
    local mat, sources
    local function get()
      mat = mat or {
        rows = rows, cols = cols,
        counts = unpack_all("I2", 2, c.tensor(prefix .. ".counts", "U16", rows)),
        gaps = c.tensor(prefix .. ".gaps", "U8"), values = c.tensor(prefix .. ".values", "I8"),
        scale = floats(c.tensor(prefix .. ".scale", "F32", rows)),
        bias = c.has(prefix .. ".bias") and floats(c.tensor(prefix .. ".bias", "F32", rows)) or nil,
      }
      return mat
    end
    local list = {}
    for i = 1, ceil((kind == "row" and cols or rows) / CHUNK) do
      list[i] = kernel(prefix .. "." .. i, function()
        sources = sources or (kind == "row" and row_sources or column_sources)(get())
        return sources[i]
      end)
    end
    return list, get
  end
  m.blocks = {}
  for l = 1, L do
    local p = "blocks." .. (l - 1) .. "."
    local blk, w = {}, nil
    blk.g1, blk.b1 = norm_params(c, p .. "norm1", d)
    blk.g2, blk.b2 = norm_params(c, p .. "norm2", d)
    blk.counts = { attn_in = c.tensor(p .. "attn_in.counts", "U16"), ff_in = c.tensor(p .. "ff_in.counts", "U16") }
    blk.attn_in, w = matrix(p .. "attn_in", d + 2 * G * (d // H), d, "row")
    blk.qkv = kernel(p .. "attn_in.epilogue", function() return qkv_source(w(), d, H, G) end)
    blk.attn_out, w = matrix(p .. "attn_out", d, d, "row")
    blk.attn_out_matrix = w
    blk.residual = kernel(p .. "attn_out.epilogue", function() return residual_source(w()) end)
    blk.ff_in, w = matrix(p .. "ff_in", ff, d, "row")
    blk.relu2 = kernel(p .. "ff_in.epilogue", function() return relu2_source(w()) end)
    blk.ff_out = matrix(p .. "ff_out", d, ff, "column")
    m.blocks[l] = blk
  end
  local hd = d // H
  local slopes = cfg.pos == "alibi" and alibi_slopes(H) or {}
  m.attention = {}
  for h = 1, H do
    m.attention[h] = kernel("attention." .. h, function() return attention_source((h - 1) * hd, hd, slopes[h]) end)
  end
  m.dot = {}
  local n = ceil(d / DOT_CHUNK)
  local size = ceil(d / n)
  for i = 1, n do
    m.dot[i] = kernel("logits." .. i, function() return dot_source((i - 1) * size, min(i * size, d), i == 1) end)
  end
  local ngc = cfg.ngram
  if ngc then
    if ngc.kind ~= "engram" or meta.version ~= "4" or not (ngc.mult and ngc.sizes and ngc.bound) then
      error(path .. ": an n-gram table this runtime does not know", 0)
    end
    local w, cols = ngc.dim // ngc.heads, (ngc.n - 1) * ngc.dim
    -- at: the block it is added before; primes[i], offsets[i], scale[i]: rows of hash table i, the rows
    -- before it, its weight scale (tables in the order of the lookups: n-gram orders 2..n, heads within)
    local ng = { at = (ngc.layer or 1) + 1, n = ngc.n, heads = ngc.heads, width = w, cols = cols,
      bound = ngc.bound, mult = {}, primes = {}, offsets = {} }
    for i, v in ipairs(ngc.mult) do ng.mult[i] = math.tointeger(tonumber(v)) end
    local rows = 0
    for _, sizes in ipairs(ngc.sizes) do
      for _, size in ipairs(sizes) do
        ng.primes[#ng.primes + 1], ng.offsets[#ng.offsets + 1] = math.tointeger(size), rows
        rows = rows + math.tointeger(size)
      end
    end
    if #ng.mult ~= ng.n or #ng.primes ~= (ng.n - 1) * ng.heads or ng.at > L then
      error(path .. ": inconsistent n-gram table", 0)
    end
    ng.scale = floats(c.tensor("ngram.table.scale", "F32", #ng.primes))
    ng.fixed = {} -- table scales for 2^24 fixed-point kernel inputs (prepare_pair replaces them)
    for i, v in ipairs(ng.scale) do ng.fixed[i] = v * FONE end
    ng.base = c.span("ngram.table", "I8", rows * w)
    if opts and opts.ngram_in_memory then
      ng.rows = c.tensor("ngram.table", "I8", rows * w)
    else
      ng.file = c.file
    end
    local wv, wk
    ng.value, wv = matrix("ngram.value", d, cols, "row")
    ng.value_out = kernel("ngram.value.epilogue", function() return scaled_source(wv()) end)
    ng.key, wk = matrix("ngram.key", d, cols, "row")
    ng.key_out = kernel("ngram.key.epilogue", function() return scaled_source(wk()) end)
    ng.counts = { (c.tensor("ngram.value.counts", "U16", d)), (c.tensor("ngram.key.counts", "U16", d)) }
    ng.gk = floats(c.tensor("ngram.norm_key.weight", "F32", d))
    ng.gh = floats(c.tensor("ngram.norm_h.weight", "F32", d))
    ng.gv = floats(c.tensor("ngram.norm_v.weight", "F32", d))
    local taps = floats(c.tensor("ngram.conv", "F32", d * 4))
    ng.taps = { {}, {}, {}, {} } -- taps[4]: the state itself; taps[3], [2], [1]: n, 2n, 3n tokens back
    for r = 1, d do
      for k = 1, 4 do ng.taps[k][r] = taps[(r - 1) * 4 + k] end
    end
    ng.fmt = "<" .. rep("f", d) -- how a state keeps its normalized value (state.nv)
    ng.e, ng.y, ng.val, ng.key_v, ng.kept, ng.c = {}, {}, {}, {}, {}, {}
    m.ngram = ng
  end
  -- scratch vectors of one step
  m.a, m.y, m.q, m.o, m.p, m.hb, m.anc, m.offs, m.acc = {}, {}, {}, {}, {}, {}, {}, {}, {}
  m.file = c.file -- stays open: tensors are read when wanted (see read_container)
  return m
end

-- The model at path with its kernels (M.load without opts.pair).
local function load_model(path, opts)
  local cache = opts and opts.cache
  local c, err = read_container(path)
  if not c then return nil, err end
  local fp = cache and fingerprint(c)
  local cache_in = cache and open_cache(cache, fp)
  if cache_in then
    local ok, m = pcall(build, c, path, cache_in, nil, opts)
    cache_in:close()
    if ok then return m end
    os.remove(cache) -- stale or damaged: generate again
  end
  local cache_out, tmp
  if cache then
    tmp = cache .. ".tmp"
    cache_out = io.open(tmp, "wb")
    if cache_out then cache_out:write(string.pack("<s4s4", "fingerprint", fp)) end
  end
  local ok, m = pcall(build, c, path, nil, cache_out, opts)
  if cache_out then
    cache_out:close()
    if ok then
      os.remove(cache)
      if not os.rename(tmp, cache) then os.remove(tmp) end
    else
      os.remove(tmp)
    end
  end
  if not ok then
    c.file:close()
    return nil, m
  end
  return m
end

-- Loads the model at path. opts.cache: path of the kernel cache, read when it matches the model file and
-- this runtime, else (re)written. opts.pair: the arithmetic of the pair steps for every state (see "Two
-- states at once"). opts.ngram_in_memory: an n-gram table is read into memory whole instead of row by row
-- from the file. Returns the model, or nil and a message. The model file stays open while the model lives.
function M.load(path, opts)
  local m, err = load_model(path, opts)
  if m and opts and opts.pair then M.prepare_pair(m) end
  return m, err
end

-- Token ids of a text: full-width ASCII forms (U+FF01..U+FF5E) are read as ASCII and U+3000 as a space,
-- as in training; characters outside the vocabulary become the unknown token.
function Model:encode(text)
  local ids, n, index, unk = {}, 0, self.index, self.unknown_token
  for _, cp in utf8.codes(text) do
    if cp >= 0xFF01 and cp <= 0xFF5E then cp = cp - 0xFEE0 elseif cp == 0x3000 then cp = 0x20 end
    n = n + 1
    ids[n] = index[cp] or unk
  end
  return ids
end

-- The attention window of state st: anc[1..n], the last min(depth + 1, context) states, st last.
local function window(m, st)
  local n = st.depth < m.context and st.depth + 1 or m.context
  local anc, s = m.anc, st
  for j = n, 1, -1 do
    anc[j] = s
    s = s.parent
  end
  return anc, n
end

-- cos and sin of position * theta_i for the rotary embeddings (cached per position).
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

-- Rotates the pairs (v[off + 2i - 1], v[off + 2i]), i = 1..#c, by the angles of c and s.
local function rotate(v, off, c, s)
  for i = 1, #c do
    local j = off + 2 * i
    local a, b = v[j - 1], v[j]
    v[j - 1], v[j] = a * c[i] - b * s[i], a * s[i] + b * c[i]
  end
end

-- First half of layer l for state st: norm, attn_in, st's keys and values; the query goes to q.
local function attention_in(m, blk, l, st, x, q)
  local a, y = m.a, m.y
  m.normf(x, a, blk.g1, blk.b1, m.d)
  local ks = blk.attn_in
  for i = 1, #ks do ks[i](a, y) end
  local base = (l - 1) * m.kv_heads
  blk.qkv(y, q, st.kv, base)
  if m.rope_inv then
    local c, s = rope_tables(m, st.pos)
    local hd, kv = m.d // m.heads, st.kv
    for h = 1, m.heads do rotate(q, (h - 1) * hd, c, s) end
    for g = 1, m.kv_heads do rotate(kv[base + g], 0, c, s) end
  end
end

-- Second half of layer l: attention over the window, attn_out, feed-forward, both into the residual x.
local function attention_out(m, blk, l, anc, n, x, q)
  local a, y, o, p, hb, att = m.a, m.y, m.o, m.p, m.hb, m.attention
  local base, per = (l - 1) * m.kv_heads, m.heads // m.kv_heads
  for h = 1, m.heads do att[h](q, anc, n, base + (h - 1) // per + 1, p, o) end
  local ks = blk.attn_out
  for i = 1, #ks do ks[i](o, y) end
  blk.residual(y, x)
  m.normf(x, a, blk.g2, blk.b2, m.d)
  ks = blk.ff_in
  for i = 1, #ks do ks[i](a, y) end
  blk.relu2(y, hb)
  ks = blk.ff_out
  for i = 1, #ks do ks[i](hb, x) end
end

-- The n-gram table (lm/model.py NgramMemory, kind "engram") ---------------------------------------------

-- The vectors looked up for state st, as fixed-point kernel inputs in e[1..cols]: for the n-gram orders
-- 2..n the hash of st's last tokens (0 before the start token), taken modulo each head's table size; each
-- row's int8 values times fixed[table] (the table's scale * the fixed point), rounded.
local function ngram_lookup(ng, st, e, fixed)
  local mult, primes, offsets, w, heads = ng.mult, ng.primes, ng.offsets, ng.width, ng.heads
  local rows, file, base = ng.rows, ng.file, ng.base
  local mix = st.token * mult[1]
  local s, slot, at = st, 0, 0
  for j = 2, ng.n do
    s = s and s.parent
    mix = mix ~ ((s and s.token or 0) * mult[j])
    for _ = 1, heads do
      slot = slot + 1
      local o = (offsets[slot] + mix % primes[slot]) * w
      local b
      if rows then
        b = { byte(rows, o + 1, o + w) }
      else
        file:seek("set", base + o)
        b = { byte(file:read(w), 1, w) }
      end
      local f = fixed[slot]
      for k = 1, w do e[at + k] = (((b[k] ~ 0x80) - 128) * f + 0.5) // 1 | 0 end
      at = at + w
    end
  end
end

-- Adds the table's output to x, the hidden state of st before block ng.at, given the two projections of
-- the looked-up vectors (val, key): val * gate, the gate from key and x, plus SiLU of the convolution over
-- the normalized val * gate of st and of the states n, 2n, 3n tokens back; st keeps its own in st.nv.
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
  local kept, c, taps = ng.kept, ng.c, ng.taps
  local t = taps[4]
  for k = 1, d do
    local v = val[k] * r * gv[k]
    kept[k] = v
    c[k] = v * t[k]
  end
  st.nv = pack(ng.fmt, table.unpack(kept, 1, d))
  local s = st
  for tap = 3, 1, -1 do
    for _ = 1, ng.n do s = s and s.parent end
    if not s then break end
    local old = { unpack(ng.fmt, s.nv) }
    t = taps[tap]
    for k = 1, d do c[k] = c[k] + old[k] * t[k] end
  end
  for k = 1, d do
    local u = c[k]
    x[k] = x[k] + val[k] + u / (1 + exp(-u))
  end
end

-- The table's part of a step for one state. In the pair-compatible arithmetic the kernel inputs are fixed
-- point at 2^ng.s and the row sums are brought back to 2^24 (K), as a pair's are.
local function ngram_add(m, st, x)
  local ng, d = m.ngram, m.d
  local e, y = ng.e, ng.y
  ngram_lookup(ng, st, e, ng.fixed)
  local ks = ng.value
  for i = 1, #ks do ks[i](e, y) end
  if ng.K then for r = 1, d do y[r] = y[r] * ng.K end end
  ng.value_out(y, ng.val)
  ks = ng.key
  for i = 1, #ks do ks[i](e, y) end
  if ng.K then for r = 1, d do y[r] = y[r] * ng.K end end
  ng.key_out(y, ng.key_v)
  ngram_finish(m, st, x, ng.val, ng.key_v)
end

-- Pair-compatible arithmetic (opts.pair). Two states can share one pass of the weight kernels when each
-- kernel input holds both, lo + hi * 2^32 (see "Two states at once"); every row sum must then fit in 32
-- bits per state. So with opts.pair the inputs of attn_in, ff_in and attn_out are fixed point at 2^s per
-- matrix instead of 2^24 (ff_out keeps 2^24: it is run once per state), and the row sums are multiplied by
-- 2^(24 - s) before the epilogues, which are the cached ones. Single steps use the same arithmetic, so
-- a state is the same whether it was computed alone or in a pair.

-- y[r] = y[r] * K, r = 1..n
local function scale_rows(y, n, K)
  for r = 1, n do y[r] = y[r] * K end
end

local function rope_state(m, l, st, q)
  if not m.rope_inv then return end
  local c, s = rope_tables(m, st.pos)
  local hd, kv, base = m.d // m.heads, st.kv, (l - 1) * m.kv_heads
  for h = 1, m.heads do rotate(q, (h - 1) * hd, c, s) end
  for g = 1, m.kv_heads do rotate(kv[base + g], 0, c, s) end
end

-- attention outputs o (2^24) to the attn_out input scale: out[k] = round(o[k] / K)
local function rescale(o, n, out, K)
  local half = K // 2
  for k = 1, n do out[k] = (o[k] + half) // K end
end

-- As attention_in, in the pair-compatible arithmetic.
local function attention_in_r(m, blk, l, st, x, q)
  local a, y, pr = m.a, m.y, blk.pr
  m.normf(x, a, pr.g1, pr.b1, m.d)
  local ks = blk.attn_in
  for i = 1, #ks do ks[i](a, y) end
  scale_rows(y, pr.rows_in, pr.K1)
  blk.qkv(y, q, st.kv, (l - 1) * m.kv_heads)
  rope_state(m, l, st, q)
end

-- As attention_out, in the pair-compatible arithmetic.
local function attention_out_r(m, blk, l, anc, n, x, q)
  local a, y, o, p, hb, att, pr = m.a, m.y, m.o, m.p, m.hb, m.attention, blk.pr
  local base, per = (l - 1) * m.kv_heads, m.heads // m.kv_heads
  for h = 1, m.heads do att[h](q, anc, n, base + (h - 1) // per + 1, p, o) end
  local d = m.d
  rescale(o, d, a, pr.K2)
  local ks = blk.attn_out
  for i = 1, #ks do ks[i](a, y) end
  scale_rows(y, d, pr.K2)
  blk.residual(y, x)
  m.normf(x, a, pr.g2, pr.b2, d)
  ks = blk.ff_in
  for i = 1, #ks do ks[i](a, y) end
  scale_rows(y, m.ff, pr.K3)
  blk.relu2(y, hb)
  ks = blk.ff_out
  for i = 1, #ks do ks[i](hb, x) end
end

-- Runs st's token up to the last layer's keys and values, which is all its descendants need; the rest
-- (finish) waits until st is scored. Many states never are (contexts, trunks computed ahead).
local function forward(m, st)
  local d, L = m.d, m.layers
  local ain, aout = attention_in, attention_out
  if m.pair then ain, aout = attention_in_r, attention_out_r end
  local token = st.token
  local x = {}
  local row = token * d
  local s = m.tok_scale[token + 1]
  local e = { byte(m.tok, row + 1, row + d) }
  if m.pos then
    local P = m.pos[st.pos + 1]
    for k = 1, d do x[k] = (e[k] - 128) * s + P[k] end
  else
    for k = 1, d do x[k] = (e[k] - 128) * s end
  end
  local anc, n = window(m, st)
  local q = m.q
  local at = m.ngram and m.ngram.at
  for l = 1, L - 1 do
    local blk = m.blocks[l]
    if l == at then ngram_add(m, st, x) end
    ain(m, blk, l, st, x, q)
    aout(m, blk, l, anc, n, x, q)
  end
  q = {}
  if L == at then ngram_add(m, st, x) end
  ain(m, m.blocks[L], L, st, x, q)
  st.x, st.q = x, q
end

-- The rest of the last layer and the final LayerNorm (fixed point), once per state, when first scored.
local function hidden(st)
  local m = st.model
  local x, L = st.x, m.layers
  local anc, n = window(m, st)
  local aout = m.pair and attention_out_r or attention_out
  aout(m, m.blocks[L], L, anc, n, x, st.q)
  local h = {}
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

-- The state after the start token.
function Model:root()
  return new_state(self, nil, self.start_token)
end

-- The state after the start token and ids.
function Model:start(ids)
  local st = self:root()
  for i = 1, #ids do st = st:extend(ids[i]) end
  return st
end

-- The state after this one and token.
function State:extend(token)
  return new_state(self.model, self, token)
end

-- Whether this state has been scored (the rest of its last layer has run).
function State:scored()
  return self.h ~= nil
end

-- Raw logit of token after this state.
function State:score(token)
  local h = self.h or hidden(self)
  local v = self.cache[token]
  if v then return v end
  local m = self.model
  local offs, acc, dot, E = m.offs, m.acc, m.dot, m.tok
  offs[1] = token * m.d
  for i = 1, #dot do dot[i](h, E, offs, 1, acc) end
  v = (acc[1] - 128 * self.hsum) * m.tok_scale[token + 1] / FONE
  self.cache[token] = v
  return v
end

-- Raw logits of a list of tokens after this state, into out (a new table when not given).
function State:scores(tokens, out)
  out = out or {}
  local h = self.h or hidden(self)
  local cache, m = self.cache, self.model
  local offs, acc, todo, seen, n = m.offs, m.acc, {}, {}, 0
  local d = m.d
  for i = 1, #tokens do
    local t = tokens[i]
    local v = cache[t]
    if v then
      out[i] = v
    elseif not seen[t] then
      n = n + 1
      offs[n], todo[n], seen[t] = t * d, t, true
    end
  end
  if n > 0 then
    local dot, E, hs, scale = m.dot, m.tok, 128 * self.hsum, m.tok_scale
    for i = 1, #dot do dot[i](h, E, offs, n, acc) end
    for i = 1, n do
      local t = todo[i]
      cache[t] = (acc[i] - hs) * scale[t + 1] / FONE
    end
    for i = 1, #tokens do out[i] = cache[tokens[i]] end
  end
  return out
end

-- Two states at once (opts.pair) ----------------------------------------------------------------------
-- The fixed-point inputs of two states share one 64-bit integer, lo + hi * 2^32, so that each MULK + ADD
-- of a weight kernel serves both (SWAR); the row sums are split again before the epilogues. Integer
-- arithmetic wraps around mod 2^64, so only the final row sums must fit their 32-bit lanes,
-- |sum| <= 2^31 - 1 in each:
--   * attn_in, ff_in (norm outputs): ||a||_2 <= max|g| * sqrt(d) + ||bias||_2, and ||q_r||_2 <= 127 *
--     sqrt(entries of row r), so 2^s is chosen with |sum| <= 2^s * ||a||_2 * ||q_r||_2 + L1 / 2 below the lane
--     for every input (Cauchy-Schwarz; the L1 term covers the rounding of the inputs);
--   * attn_out (attention outputs, no useful bound): 2^15, and each pass checks sum_k |x_k| * colmax_k
--     (colmax: largest |q| of column k) for both states, running them one at a time when it could overflow;
--   * ff_out runs once per state (its inputs are mostly zeros, which the single kernel skips);
--   * the n-gram table's two projections (looked-up vectors): their Euclidean norm is at most the file's
--     ngram.bound, so 2^s is chosen as for attn_in with that in place of the norm's bound.
-- Both lanes take exactly the integers a single step would, so the results are bit-identical.

local T32, H31, M32 = 4294967296, 2147483648, 4294967295
local LANE = 2147483647
local S_ATTN_OUT = 15
M.pair_counts = { pairs = 0, fallbacks = 0 } -- attn_out passes run as a pair / one state at a time
M.pair_limit = LANE                            -- the attn_out check's limit (lower only to test the fallback)

-- Largest s (<= 24) with 2^s * bound + slack <= LANE.
local function lane_scale(bound, slack)
  local s = 24
  while s > 0 and 2.0 ^ s * bound + slack > LANE do s = s - 1 end
  return s
end

-- Norm weights and biases (both times 2^s, bias + 0.5 for the rounding) and the input scale of the matrix
-- behind the norm (rows r with at most count entries, from counts: U16 per row).
local function norm_scale(m, g, b, counts, rows)
  local d = m.d
  local gmax, bsq = 0, 0
  for k = 1, d do
    local v = math.abs(g[k] / FONE)
    if v > gmax then gmax = v end
    local u = (b[k] - 0.5) / FONE
    bsq = bsq + u * u
  end
  local cmax = 0
  for _, n in ipairs(unpack_all("I2", 2, counts)) do if n > cmax then cmax = n end end
  local bound = (gmax * sqrt(d) + sqrt(bsq)) * 127 * sqrt(cmax) * 1.0001 -- margin for float rounding
  local s = lane_scale(bound, 127 * cmax / 2 + 1)
  local f = 2.0 ^ s / FONE
  local gs, bs = {}, {}
  for k = 1, d do gs[k], bs[k] = g[k] * f, (b[k] - 0.5) * f + 0.5 end
  return s, gs, bs
end

-- Sets up the pair-compatible arithmetic (opts.pair at load).
function M.prepare_pair(m)
  for l = 1, m.layers do
    local blk = m.blocks[l]
    local pr = { rows_in = m.d + 2 * m.kv_heads * (m.d // m.heads) }
    local s1, s3
    s1, pr.g1, pr.b1 = norm_scale(m, blk.g1, blk.b1, blk.counts.attn_in, pr.rows_in)
    s3, pr.g2, pr.b2 = norm_scale(m, blk.g2, blk.b2, blk.counts.ff_in, m.ff)
    pr.s = { attn_in = s1, attn_out = S_ATTN_OUT, ff_in = s3 }
    pr.K1, pr.K2, pr.K3 = 1 << (24 - s1), 1 << (24 - S_ATTN_OUT), 1 << (24 - s3)
    blk.pr = pr
  end
  m.pair = { xA = {}, xB = {}, a = {}, y = {}, yA = {}, yB = {}, qA = {}, qB = {}, oA = {}, oB = {},
    pA = {}, pB = {}, hA = {}, hB = {}, ancA = {}, ancB = {}, rA = {}, rB = {} }
  local ng = m.ngram
  if ng then
    local cmax = 0
    for _, counts in ipairs(ng.counts) do
      for _, n in ipairs(unpack_all("I2", 2, counts)) do if n > cmax then cmax = n end end
    end
    ng.s = lane_scale(ng.bound * 127 * sqrt(cmax) * 1.0001, 127 * cmax / 2 + 1)
    ng.K = 1 << (24 - ng.s)
    for i, v in ipairs(ng.scale) do ng.fixed[i] = v * 2.0 ^ ng.s end
    ng.eB, ng.valB, ng.keyB = {}, {}, {}
  end
end

-- colmax of a block's attn_out (largest |q| per column), read from the file when first needed.
local function colmax(blk, d)
  if blk.pr.colmax then return blk.pr.colmax end
  local cm = {}
  for k = 1, d do cm[k] = 0 end
  each_row(blk.attn_out_matrix(), function(_, cols, vals, n)
    for i = 1, n do
      local c, v = cols[i] + 1, vals[i] < 0 and -vals[i] or vals[i]
      if v > cm[c] then cm[c] = v end
    end
  end)
  blk.pr.colmax = cm
  return cm
end

-- The norms of xA and xB into out as lo + hi * 2^32: the same integers m.normf gives each.
local function norm2(m, xA, xB, out, g, b)
  local d = m.d
  local muA, muB, vA, vB = 0, 0, 0, 0
  if m.normf == layer_norm then
    for k = 1, d do muA, muB = muA + xA[k], muB + xB[k] end
    muA, muB = muA / d, muB / d
    for k = 1, d do
      local u, w = xA[k] - muA, xB[k] - muB
      vA, vB = vA + u * u, vB + w * w
    end
    local rA, rB = 1 / sqrt(vA / d + EPS), 1 / sqrt(vB / d + EPS)
    for k = 1, d do
      out[k] = (((xA[k] - muA) * rA * g[k] + b[k]) // 1 | 0) + (((xB[k] - muB) * rB * g[k] + b[k]) // 1 | 0) * T32
    end
  else
    for k = 1, d do
      local u, w = xA[k], xB[k]
      vA, vB = vA + u * u, vB + w * w
    end
    local rA, rB = 1 / sqrt(vA / d + EPS), 1 / sqrt(vB / d + EPS)
    for k = 1, d do out[k] = ((xA[k] * rA * g[k] + b[k]) // 1 | 0) + ((xB[k] * rB * g[k] + b[k]) // 1 | 0) * T32 end
  end
end

-- Packed row sums y -> yA, yB, each times K (the scale of the single steps' epilogue inputs).
local function split(y, n, yA, yB, K)
  for r = 1, n do
    local v = y[r]
    local lo = ((v + H31) & M32) - H31
    yA[r], yB[r] = lo * K, ((v - lo) // T32) * K
  end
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

local function attention_in2(m, blk, l, sA, sB, xA, xB, qA, qB)
  local P, pr = m.pair, blk.pr
  norm2(m, xA, xB, P.a, pr.g1, pr.b1)
  local ks, y = blk.attn_in, P.y
  for i = 1, #ks do ks[i](P.a, y) end
  split(y, pr.rows_in, P.yA, P.yB, pr.K1)
  local base = (l - 1) * m.kv_heads
  blk.qkv(P.yA, qA, sA.kv, base)
  blk.qkv(P.yB, qB, sB.kv, base)
  rope_state(m, l, sA, qA)
  rope_state(m, l, sB, qB)
end

local function attention_out2(m, blk, l, ancA, nA, ancB, nB, xA, xB, qA, qB)
  local P, pr, att, d = m.pair, blk.pr, m.attention, m.d
  local base, per = (l - 1) * m.kv_heads, m.heads // m.kv_heads
  for h = 1, m.heads do att[h](qA, ancA, nA, base + (h - 1) // per + 1, P.pA, P.oA) end
  for h = 1, m.heads do att[h](qB, ancB, nB, base + (h - 1) // per + 1, P.pB, P.oB) end
  local rA, rB, K, cm = P.rA, P.rB, pr.K2, colmax(blk, d)
  rescale(P.oA, d, rA, K)
  rescale(P.oB, d, rB, K)
  local gA, gB = 0, 0
  for k = 1, d do
    local u, v, c = rA[k], rB[k], cm[k]
    gA = gA + (u < 0 and -u or u) * c
    gB = gB + (v < 0 and -v or v) * c
  end
  local ks = blk.attn_out
  local limit = M.pair_limit
  if gA <= limit and gB <= limit then
    local a, y = P.a, P.y
    for k = 1, d do a[k] = rA[k] + rB[k] * T32 end
    for i = 1, #ks do ks[i](a, y) end
    split(y, d, P.yA, P.yB, K)
    M.pair_counts.pairs = M.pair_counts.pairs + 1
  else -- could overflow a lane: one state at a time, the same integers
    for i = 1, #ks do ks[i](rA, P.yA) end
    for i = 1, #ks do ks[i](rB, P.yB) end
    scale_rows(P.yA, d, K)
    scale_rows(P.yB, d, K)
    M.pair_counts.fallbacks = M.pair_counts.fallbacks + 1
  end
  blk.residual(P.yA, xA)
  blk.residual(P.yB, xB)
  norm2(m, xA, xB, P.a, pr.g2, pr.b2)
  ks = blk.ff_in
  for i = 1, #ks do ks[i](P.a, P.y) end
  split(P.y, m.ff, P.yA, P.yB, pr.K3)
  blk.relu2(P.yA, P.hA)
  blk.relu2(P.yB, P.hB)
  ks = blk.ff_out
  for i = 1, #ks do ks[i](P.hA, xA) end
  for i = 1, #ks do ks[i](P.hB, xB) end
end

-- ngram_add for two states in one pass of the projections' kernels.
local function ngram_add2(m, sA, sB, xA, xB)
  local ng, P, d = m.ngram, m.pair, m.d
  local e, eB, y = ng.e, ng.eB, ng.y
  ngram_lookup(ng, sA, e, ng.fixed)
  ngram_lookup(ng, sB, eB, ng.fixed)
  for k = 1, ng.cols do e[k] = e[k] + eB[k] * T32 end
  local ks = ng.value
  for i = 1, #ks do ks[i](e, y) end
  split(y, d, P.yA, P.yB, ng.K)
  ng.value_out(P.yA, ng.val)
  ng.value_out(P.yB, ng.valB)
  ks = ng.key
  for i = 1, #ks do ks[i](e, y) end
  split(y, d, P.yA, P.yB, ng.K)
  ng.key_out(P.yA, ng.key_v)
  ng.key_out(P.yB, ng.keyB)
  ngram_finish(m, sA, xA, ng.val, ng.key_v)
  ngram_finish(m, sB, xB, ng.valB, ng.keyB)
end

-- A new state after parent and token, its input vector in x (forward's first lines).
local function begin_state(m, parent, token, x)
  local depth = parent.depth + 1
  local st = setmetatable({ model = m, parent = parent, depth = depth, token = token, kv = {},
    pos = (depth < m.context or m.rope_inv) and depth or m.context - 1 }, State)
  local d = m.d
  local row = token * d
  local s = m.tok_scale[token + 1]
  local e = { byte(m.tok, row + 1, row + d) }
  if m.pos then
    local P = m.pos[st.pos + 1]
    for k = 1, d do x[k] = (e[k] - 128) * s + P[k] end
  else
    for k = 1, d do x[k] = (e[k] - 128) * s end
  end
  return st
end

-- The layers of the begun states a and b in one pass, layer by layer: b may be a's child, since a's keys and
-- values of a layer are made (attention_in2) before either attends over that layer (attention_out2).
local function run_pair(self, a, b, xA, xB)
  local P, L = self.pair, self.layers
  local nA, nB = window_into(self, a, P.ancA), window_into(self, b, P.ancB)
  local qA, qB = P.qA, P.qB
  local at = self.ngram and self.ngram.at
  for l = 1, L - 1 do
    local blk = self.blocks[l]
    if l == at then ngram_add2(self, a, b, xA, xB) end
    attention_in2(self, blk, l, a, b, xA, xB, qA, qB)
    attention_out2(self, blk, l, P.ancA, nA, P.ancB, nB, xA, xB, qA, qB)
  end
  qA, qB = {}, {}
  if L == at then ngram_add2(self, a, b, xA, xB) end
  attention_in2(self, self.blocks[L], L, a, b, xA, xB, qA, qB)
  a.x, a.q, b.x, b.q = xA, qA, xB, qB
  return a, b
end

-- sA:extend(tA) and sB:extend(tB) in one pass (any two states of this model, any depths; sA may be sB).
function Model:extend2(sA, tA, sB, tB)
  assert(self.pair, "extend2 needs the model loaded with opts.pair")
  assert(sA.model == self and sB.model == self, "states of another model")
  local xA, xB = {}, {}
  return run_pair(self, begin_state(self, sA, tA, xA), begin_state(self, sB, tB, xB), xA, xB)
end

-- The states after st and ids[i], after st and ids[i..i+1], ..., after st and ids[i..j], into out[i..j]
-- (a new table when not given); returns the last one (st when j < i). Two consecutive ones are computed in
-- one pass (a state and its child, as extend2 computes two states), bit-identical to st:extend(ids[i]),
-- then :extend(ids[i + 1]) and so on. Without opts.pair, one at a time.
function Model:extend_chain(st, ids, i, j, out)
  out = out or {}
  local k = i
  if self.pair then
    while k < j do
      local xA, xB = {}, {}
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

-- The final norm of a state whose last layer has run (as hidden does).
local function close(m, st)
  local h = {}
  m.normf(st.x, h, m.final_g, m.final_b, m.d)
  local sum = 0
  for k = 1, m.d do sum = sum + h[k] end
  st.h, st.hsum, st.x, st.q, st.cache = h, sum, nil, nil, {}
end

-- a:scores(tokensA, outA), b:scores(tokensB, outB); when neither has been scored yet (and a ~= b), the rest
-- of their last layer runs in one pass. Returns outA, outB.
function Model:scores2(a, tokensA, b, tokensB, outA, outB)
  assert(self.pair, "scores2 needs the model loaded with opts.pair")
  if not a.h and not b.h and a ~= b then
    local P, L = self.pair, self.layers
    local nA, nB = window_into(self, a, P.ancA), window_into(self, b, P.ancB)
    attention_out2(self, self.blocks[L], L, P.ancA, nA, P.ancB, nB, a.x, b.x, a.q, b.q)
    close(self, a)
    close(self, b)
  end
  return a:scores(tokensA, outA), b:scores(tokensB, outB)
end

return M
