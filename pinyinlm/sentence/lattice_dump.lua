-- lua_translator that writes, for each input listed in LATTICE_CASES, the engine's word lattice as one
-- JSON line to LATTICE_OUT: {"keys": ..., "engine": first candidate of the schema's own translator,
-- "edges": [[start, end, text, dictionary weight, preedit], ...]} (byte offsets into the keys), in the
-- engine's order, at most LATTICE_LIMIT (default 200) words per start. Yields nothing.
local D = {}

local function json_string(s)
  return '"' .. s:gsub('[%c"\\]', function(c) return string.format("\\u%04x", c:byte()) end) .. '"'
end

function D.init(env)
  env.tr = Component.Translator(env.engine, "", "script_translator@translator")
  env.out = io.open(os.getenv("LATTICE_OUT"), "a")
  env.limit = tonumber(os.getenv("LATTICE_LIMIT") or "200")
  env.cases = {}
  for line in io.lines(os.getenv("LATTICE_CASES")) do env.cases[line:match("^[^\t]*")] = true end
end

function D.func(input, seg, env)
  if not env.cases[input] then return end
  env.cases[input] = nil
  local parts, todo, seen = {}, { 0 }, { [0] = true }
  while #todo > 0 do
    local s = table.remove(todo)
    if s < #input then
      local sg = Segment(s, #input)
      sg.tags = seg.tags
      local n = 0
      for c in env.tr:query(input:sub(s + 1), sg):iter() do
        if c.type ~= "sentence" then
          n = n + 1
          if n > env.limit then break end
          local e = s + (c._end - c.start)
          local ph = c:get_genuine():to_phrase()
          parts[#parts + 1] = string.format("[%d,%d,%s,%.4f,%s]", s, e, json_string(c.text), ph and ph.weight or 0,
            json_string(c.preedit))
          if not seen[e] then seen[e] = true; todo[#todo + 1] = e end
        end
      end
    end
  end
  local engine = ""
  for c in env.tr:query(input, seg):iter() do engine = c.text; break end
  env.out:write(string.format('{"keys":%s,"engine":%s,"edges":[%s]}\n', json_string(input), json_string(engine),
    table.concat(parts, ",")))
  env.out:flush()
end

return D
