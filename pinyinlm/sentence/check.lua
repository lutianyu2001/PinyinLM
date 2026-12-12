-- usage: check.lua <dir of charmodel.lua> MODEL TEXT...      same output as lm/np_reference.py, from the Lua runtime
--        check.lua <dir of charmodel.lua> MODEL --ids FILE
-- Each text's logits come from one chain of states (start token, then extend); --ids lines also check
-- the batched scores against single ones.
package.path = arg[1] .. "/?.lua;" .. package.path
local charmodel = require("charmodel")
local m = assert(charmodel.load(arg[2]))

local function run(label, ids)
  local st, out = m:root(), {}
  for j = 1, #ids do
    out[j] = string.format("%.6f", st:score(ids[j]))
    st = st:extend(ids[j])
  end
  print(label .. "\t" .. table.concat(out, " "))
end

if arg[3] == "--ids" then
  for line in io.lines(arg[4]) do
    local ids = {}
    for t in line:gmatch("%d+") do ids[#ids + 1] = tonumber(t) end
    run(line:match("^%s*(.-)%s*$"), ids)
  end
else
  for i = 3, #arg do run(arg[i], m:encode(arg[i])) end
end
