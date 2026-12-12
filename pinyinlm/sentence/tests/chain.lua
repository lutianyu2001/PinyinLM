-- usage: lua tests/chain.lua <dir of charmodel.lua> MODEL   (also under luajit: charmodel_jit.lua)
-- model:extend_chain against one extend at a time: chains of odd and even lengths must give states whose keys,
-- values, n-gram vector and final hidden vector are equal, bit for bit. Prints the count compared and exits 1 on
-- any difference.
package.path = arg[1] .. "/?.lua;" .. package.path
local charmodel = require(jit and "charmodel_jit" or "charmodel")
local m = assert(charmodel.load(assert(arg[2], "usage: lua tests/chain.lua DIR MODEL"), { pair = true }))
local bad, n = 0, 0
local hd2 = 2 * (m.d / m.heads) -- a key and a value per group
local function same(a, b, what)
  for k, v in pairs(a.kv) do
    for i = 1, hd2 do
      if v[i] ~= b.kv[k][i] then bad = bad + 1; print("keys/values differ", what); return end
    end
  end
  if type(a.nv) == "string" then -- charmodel.lua: packed float32; charmodel_jit.lua: a float32 array from 0
    if a.nv ~= b.nv then bad = bad + 1; print("n-gram vector differs", what); return end
  elseif a.nv then
    for i = 0, m.d - 1 do if a.nv[i] ~= b.nv[i] then bad = bad + 1; print("n-gram vector differs", what); return end end
  end
  a:scores({}); b:scores({})
  for i = 1, m.d do if a.h[i] ~= b.h[i] then bad = bad + 1; print("hidden vector differs", what); return end end
  n = n + 1
end
local texts = { "截至2014年,该校有中央财政支持重点建设专业", "2017年5月25日,我公司接待了来自巴基斯坦的贵客。在公司领导的陪同下",
  "羟丙基甲基纤维素醚在硅藻泥中具有水溶性好", "七个字的一句话" }
for c, text in ipairs(texts) do
  local ids = m:encode(text)
  local r = m:root()
  local seq, s = {}, r
  for i = 1, #ids do s = s:extend(ids[i]); seq[i] = s end
  local ch = {}
  local mid = math.floor(#ids / 2) + c % 2 -- the first chain odd or even
  m:extend_chain(m:extend_chain(r, ids, 1, mid, ch), ids, mid + 1, #ids, ch)
  for i = 1, #ids do same(seq[i], ch[i], c .. ":" .. i) end
end
print(string.format("%d states compared, %d differences", n, bad))
os.exit(bad == 0 and 0 or 1)
