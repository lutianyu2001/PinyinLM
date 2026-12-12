"""Runs a Lua script on Lua 5.4 (the version librime-lua links; lupa ships it), like the standalone `lua`
interpreter: global `arg` (arg[0] = the script, arg[1..] = its arguments), arguments also passed as `...`.

usage: python run_lua.py SCRIPT [ARGS...]      (pixi run lua SCRIPT [ARGS...])
"""

import sys

from lupa import lua54


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    lua = lua54.LuaRuntime()
    lua.globals().arg = lua.table_from({i: a for i, a in enumerate(sys.argv[1:])})
    run = lua.eval("function(path, ...) local f, err = loadfile(path) if not f then error(err, 0) end "
                   "f(...) io.stdout:flush() end")
    try:
        run(*sys.argv[1:])
    except lua54.LuaError as e:
        sys.stdout.flush()
        print(f"lua: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
