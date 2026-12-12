-- usage: bench_step.lua <dir of charmodel.lua> MODEL... — per model: load time (without the kernel cache,
-- then writing and then reading it at MODEL.cache), Lua heap after load, one model step at position 30
-- (a typical context plus a few characters): extend alone (stops at the last layer's keys and values) and
-- extend + the first score (the whole step), the logit of one more token (alone and in a batch of 50) and
-- the heap a scored state takes
package.path = arg[1] .. "/?.lua;" .. package.path
local charmodel = require("charmodel")

local function heap()
  collectgarbage()
  collectgarbage()
  return collectgarbage("count") * 1024
end

local function timed(f)
  local t0 = os.clock()
  local r = f()
  return os.clock() - t0, r
end

for i = 2, #arg do
  local path = arg[i]
  local cache = path .. ".cache"
  os.remove(cache)
  local base = heap()
  local cold = timed(function() return assert(charmodel.load(path)) end)
  local write = timed(function() return assert(charmodel.load(path, { cache = cache })) end)
  collectgarbage()
  local before = heap()
  local warm, m = timed(function() return assert(charmodel.load(path, { cache = cache })) end)
  assert(m.cache_used)
  local size = heap() - before
  local st = m:root()
  for p = 1, 29 do st = st:extend(100 + p) end -- st.depth == 29: the next step is at position 30
  local best, full = math.huge, math.huge
  for _ = 1, 5 do
    local t = timed(function() for _ = 1, 20 do st:extend(500) end end)
    best = math.min(best, t / 20)
    t = timed(function() for _ = 1, 20 do st:extend(500):score(5) end end)
    full = math.min(full, t / 20)
  end
  local h0 = heap()
  local a, b = {}, {}
  for k = 1, 50 do a[k] = st:extend(600 + k); a[k]:score(5) end
  local per_state = (heap() - h0) / 50
  for k = 1, 50 do b[k] = st:extend(700 + k); b[k]:score(5) end
  local one = timed(function() for k = 1, 50 do local s = a[k]; for t = 1, 200 do s:score(t + 10) end end end) / 1e4
  local list = {}
  for k = 1, 50 do list[k] = 1000 + 37 * k end
  local batch = timed(function() for k = 1, 50 do b[k]:scores(list) end end) / 2500
  print(string.format("%s  %dx%d %s %s kv %d/%d  load %.2f s (writing the cache %.2f s, from the cache %.3f s), heap %.1f MB, "
    .. "step %.2f ms (extend %.2f ms), logit %.1f us (in a batch of 50: %.1f us), state %.1f KB",
    path:match("[^/]*$"), m.layers, m.d, m.position, m.norm, m.kv_heads, m.heads,
    cold, write, warm, size / 2 ^ 20, full * 1000, best * 1000, one * 1e6,
    batch * 1e6, per_state / 1024))
  m, st, a, b = nil, nil, nil, nil
  _ = base
end
