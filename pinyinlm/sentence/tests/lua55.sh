#!/bin/sh
# tests/lua55.sh: the plugin under Lua 5.5, which some distributions' librime-lua uses (Arch's librime 1.18.0,
# liblua 5.5.1). Its Lua files parse (5.5 makes for-loop variables read-only, so assigning to one fails to load),
# and no call takes utf8.offset's results whole: 5.5 returns the character's end after its start, so
# s:sub(utf8.offset(s, i)) cuts one character where 5.4 gave the rest of s; such a call wraps utf8.offset in
# parentheses, which keeps the start alone. Runs conda-forge's lua 5.5 through pixi exec. Ends with PASS or FAIL.
# usage: tests/lua55.sh [<DIR>]   (default: this directory's parent, the plugin's sources)
here=${1:-$(cd "$(dirname "$0")/.." && pwd)}
pixi exec -s 'lua>=5.5,<5.6' -- sh -c '
  cd "$1" && luac -p sentence_maker.lua charmodel.lua && lua -e "
    local bad = 0
    for _, f in ipairs({ \"sentence_maker.lua\", \"charmodel.lua\" }) do
      local n = 0
      for line in io.lines(f) do
        n = n + 1
        local code = line:gsub(\"%-%-.*$\", \"\")
        local from = 1
        while true do
          local s, e = code:find(\"utf8%.offset%b()\", from)
          if not s then break end
          local pre = code:sub(1, s - 1) -- an argument of a call, an item of a list or a returned value, last of them
          local before = pre:match(\"[%w_%)%]]%s*%(%s*$\") or pre:match(\"[,{]%s*$\") or pre:match(\"return%s*$\")
          local after = code:sub(e + 1):match(\"^%s*([%)}])\")
          if before and (after or code:sub(e + 1):match(\"^%s*$\")) then
            print(f .. \":\" .. n .. \": utf8.offset passes both its results on: \" .. line:match(\"^%s*(.-)%s*$\"))
            bad = bad + 1
          end
          from = e + 1
        end
      end
    end
    os.exit(bad == 0)"' sh "$here" < /dev/null \
  && echo PASS || { echo FAIL; exit 1; }
