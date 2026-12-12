-- usage: lua tests/resolve.lua <dir of sentence_maker.lua>   (M.resolve: which file names are absolute paths)
package.path = arg[1] .. "/?.lua;" .. package.path
-- the engine calls made when the module loads and by M.resolve
rime_api = { get_user_data_dir = function() return "/u" end, get_shared_data_dir = function() return "/s" end }
local sm = require("sentence_maker")
local cases = {
  { "pinyinlm.safetensors", "/u/pinyinlm.safetensors" },
  { "models/a.safetensors", "/u/models/a.safetensors" },
  { "/home/x/a.safetensors", "/home/x/a.safetensors" },
  { "C:/Users/x/a.safetensors", "C:/Users/x/a.safetensors" },
  { "d:\\x\\a.safetensors", "d:\\x\\a.safetensors" },
  { "\\\\server\\share\\a.safetensors", "\\\\server\\share\\a.safetensors" },
  { "C:a.safetensors", "/u/C:a.safetensors" }, -- a drive without a slash is not an absolute path
  { "ab:/x", "/u/ab:/x" },
}
local bad = 0
for _, c in ipairs(cases) do
  local got = sm.resolve(c[1])
  if got ~= c[2] then bad = bad + 1; print("FAIL", c[1], got, "expected " .. c[2]) end
end
print(bad == 0 and "resolve: ok (" .. #cases .. " cases)" or "resolve: " .. bad .. " failed")
os.exit(bad == 0 and 0 or 1)
