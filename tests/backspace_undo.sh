#!/bin/bash
# BackSpace right after a commit takes back what the commit taught, as the engine does without the plugin: the
# engine's own learning and a correction the plugin learned (learn_corrections), together; and a word picked is
# counted once. Types three scripted sessions (tests/session.c) in fresh copies of the user directory, each synced at
# its end, and reads the synced user dictionary:
#   kept       今 picked, then the sentence for the rest, committed: 今天天气不错 learned (c=1), 今 counted once (c=1)
#   corrected  the same, then BackSpace: nothing left with a commit
#   picked     青海 and 湖 picked from the engine's own words, committed, then BackSpace: nothing left with a commit
# Builds its own program against the librime the driver in eval/ was built for (driver.librime).
# usage: bash tests/backspace_undo.sh USER_DIR YAML
#   USER_DIR  a rime-ice user directory
#   YAML      a patch that sets up PinyinLM with a model that exists
# With LUA_DIR set, sentence_maker.lua and charmodel.lua are taken from that directory instead (to see the test
# fail on a copy without the fix).
set -e
H=$(cd "$(dirname "$0")/.." && pwd)
U=${1:?usage: backspace_undo.sh USER_DIR YAML}; Y=${2:?usage: backspace_undo.sh USER_DIR YAML}
L=${LUA_DIR:-$H/plugin}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
prefix=$(cut -f1 "$H/eval/driver.librime")
rpath=$(readelf -d "$H/eval/driver" | sed -n 's/.*rpath: \[\(.*\)\]/\1/p')
gcc -O1 -o $T/session "$H/tests/session.c" -I"$H/eval" -I"$prefix/include" -L"$prefix/lib" -lrime \
  -Wl,--disable-new-dtags,-rpath,"$rpath"
correction='type jintiantianqibucuo
pickt 今
key space'
picked='type qinghaihu
pickt 青海
pickt 湖'
bad=0
run() {  # NAME SCRIPT: the session's synced user dictionary, its entries only, in $T/NAME.userdb
  local d=$T/$1
  cp -a "$U" $d; rm -rf $d/*.userdb $d/sync; mkdir -p $d/lua
  cp "$Y" $d/rime_ice.custom.yaml; cp "$L/sentence_maker.lua" "$L/charmodel.lua" $d/lua/
  printf '%s\n' "$2" | $T/session $d rime_ice > $T/$1.out 2> $T/$1.err < /dev/stdin || { echo "FAIL: $1: the session failed"; bad=1; }
  grep -q 'PinyinLM 未加载' $T/$1.out && { echo "FAIL: $1: the model did not load"; bad=1; }
  cat $d/sync/*/rime_ice.userdb.txt 2> /dev/null | grep -v '^#' > $T/$1.userdb || true
}
committed() {  # NAME: the entries with a commit count above 0, as "text c"
  awk -F'\t' '{ if (match($3, /c=-?[0-9]+/)) { c = substr($3, RSTART + 2, RLENGTH - 2) + 0; if (c > 0) print $2, c } }' $T/$1.userdb
}
run kept "$correction"
run corrected "$correction
key BackSpace"
run picked "$picked
key BackSpace"
grep -qx '= 今天天气不错' $T/kept.out || { echo "FAIL: kept: 今天天气不错 was not committed"; bad=1; }
committed kept | grep -qx '今天天气不错 1' || { echo "FAIL: kept: the correction was not learned once"; bad=1; }
committed kept | grep -qx '今 1' || { echo "FAIL: kept: 今 was not counted once: $(committed kept | grep '^今 ')"; bad=1; }
for n in corrected picked; do
  [ -z "$(committed $n)" ] || { echo "FAIL: $n: BackSpace left" $(committed $n); bad=1; }
done
[ $bad = 0 ] && echo "backspace_undo: ok (a correction learned once; BackSpace took back the correction and the engine's own words)"
[ $bad = 0 ] || { echo "--- the engine's log"; grep -hv '^I' $T/*.err | tail -20; }
exit $bad
