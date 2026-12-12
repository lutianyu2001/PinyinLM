#!/bin/sh
# No text stands twice in the menu, whatever the input's length: types inputs of more than long_keys keys (64), where
# the menu after the sentence keeps the engine's order and the engine composes the same sentence as the model for
# some of them, and shorter ones, and looks for a repeated text among the first 60 candidates of each. The user's data
# stays untouched: the session runs in a fresh copy of the user directory.
# Builds its own program against the librime the driver in eval/ was built for (driver.librime).
# usage: sh tests/long_input.sh USER_DIR YAML
#   USER_DIR  a rime-ice user directory
#   YAML      a patch that sets up PinyinLM with a model that exists
# With LUA_DIR set, sentence_maker.lua and charmodel.lua are taken from that directory instead (to see the test
# fail on a copy without the fix).
set -e
H=$(cd "$(dirname "$0")/.." && pwd)
U=${1:?usage: long_input.sh USER_DIR YAML}; Y=${2:?usage: long_input.sh USER_DIR YAML}
L=${LUA_DIR:-$H/plugin}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT; trap 'exit 129' HUP; trap 'exit 130' INT; trap 'exit 143' TERM
prefix=$(cut -f1 "$H/eval/driver.librime")
rpath=$(readelf -d "$H/eval/driver" | sed -n 's/.*rpath: \[\(.*\)\]/\1/p')
gcc -O1 -o "$T/session" "$H/tests/session.c" -I"$H/eval" -I"$prefix/include" -L"$prefix/lib" -lrime \
  -Wl,--disable-new-dtags,-rpath,"$rpath"
cp -a "$U" "$T/user"; rm -rf "$T"/user/*.userdb "$T/user/sync"; mkdir -p "$T/user/lua"
cp "$Y" "$T/user/rime_ice.custom.yaml"; cp "$L/sentence_maker.lua" "$L/charmodel.lua" "$T/user/lua/"
for keys in \
  womenmingtianzaoshangyiqiquxuexiaoshangkeranhouzhongwuzaishitangchifanxiawuhuijiaxiuxi \
  zhegewentifeichangzhongyaosuoyiwomenxuyaorenzhentaolunranhouzuochuzhengquedejueding \
  zhongguoshiyigelishiyoujiudeguojiayongyoufengfudewenhuayichanhemeilideziranfengguang \
  tamenzaibeijinggongzuolehenduonianxianzaidasuanhuidaojiaxiangkaiyijiaxiaocanting \
  womenmingtianzaoshangyiqiquxuexiao jintiantianqihenhao shi; do
  printf 'type %s\nmenu 60\n' "$keys"
done > "$T/script"
"$T/session" "$T/user" rime_ice < "$T/script" > "$T/out" 2> "$T/err" ||
  { echo "FAIL: the session failed"; tail -5 "$T/err"; exit 1; }
if grep -q 'PinyinLM 未加载' "$T/out"; then echo "FAIL: the model did not load"; exit 1; fi
awk '
  function keys(s) { gsub(/[^a-z]/, "", s); return length(s) }
  /^> / { n++; long += keys($0) > 64; split("", at); next }
  /^  [0-9]+ / {
    i = $1; text = $0; sub(/^  [0-9]+ /, "", text); listed++
    if (text in at) { printf "FAIL: input %d: candidate %d repeats candidate %d: %s\n", n, i, at[text], text; bad = 1 }
    else at[text] = i
  }
  END {
    if (n != 7 || long != 4 || listed < 70) {
      printf "FAIL: %d menus, %d long, %d candidates\n", n, long, listed
      bad = 1
    }
    if (!bad)
      printf "long_input: ok (%d menus, %d of them past 64 keys, %d candidates, no text twice)\n", n, long, listed
    exit bad
  }' "$T/out"
