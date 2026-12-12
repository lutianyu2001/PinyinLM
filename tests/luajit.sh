#!/bin/bash
# Under LuaJIT the sentence maker must start and give the menus it gives under Lua 5.4: a run of the real engine on
# a librime built against LuaJIT (librime-lua with -DLUA_VERSION=luajit) against the driver in eval/
# (Lua 5.4), on four inputs whose first candidate from PinyinLM differs from rime-ice's own. When the sentence
# maker fails to start under LuaJIT, Rime goes on with rime-ice's candidates and only its log says so; this test
# fails then. usage: bash tests/luajit.sh USER_DIR YAML JIT_PREFIX [EXTRA_RPATH]
#   USER_DIR     a rime-ice user directory
#   YAML         a patch that sets up PinyinLM
#   JIT_PREFIX   librime built against LuaJIT
#   EXTRA_RPATH  where its LuaJIT and libstdc++ are, if not on its own rpath
set -e
H=$(cd "$(dirname "$0")/.." && pwd)
U=${1:?usage: luajit.sh USER_DIR YAML JIT_PREFIX [EXTRA_RPATH]}; Y=${2:?}; P=$(realpath "${3:?}")
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
gcc -O1 -o $T/driver-jit $H/eval/driver.c -I"$P/include" -L"$P/lib" -lrime -Wl,--disable-new-dtags,-rpath,"$P/lib${4:+:$4}"
printf '%s\t\n' zaigongsilingdaodepeitongxia jianyumeizhaishouyilvzoudijiduitelangpu \
  baidengzhengfuxiwangyiqiangyingzitai gaixiaoyouzhongyangcaizhengzhichizhongdianjianshezhuanye > $T/in.tsv
run() { # NAME DRIVER -> $T/NAME.out
  local d=$T/$1; cp -a "$U" $d; rm -rf $d/*.userdb $d/sync; mkdir -p $d/lua
  cp "$Y" $d/rime_ice.custom.yaml; cp $H/plugin/sentence_maker.lua $H/plugin/charmodel.lua $H/plugin/charmodel_jit.lua $d/lua/
  SENTENCE_MAKER_CONTEXT_PROPERTY=1 $2 $d rime_ice 5 < $T/in.tsv > $T/$1.out 2> $T/$1.err
}
run lua "$H/eval/driver"; run jit $T/driver-jit
bad=0
n=$(grep -c '^  [0-9]' $T/lua.out || true)
[ "$n" -ge 4 ] || { echo "FAIL: under Lua 5.4, $n candidates for 4 inputs"; cat $T/lua.out $T/lua.err; bad=1; }
cmp -s $T/lua.out $T/jit.out || { echo "FAIL: the menus under LuaJIT differ from Lua 5.4's"; diff $T/lua.out $T/jit.out | head -20
  grep -h "$T/jit/" /tmp/rime.*ERROR* 2>/dev/null | tail -3; bad=1; }
[ $bad = 0 ] && echo "luajit: ok (4 inputs, $n candidates, the same menus under LuaJIT and Lua 5.4)"
exit $bad
