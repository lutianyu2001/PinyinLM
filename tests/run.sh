#!/bin/bash
# Runs every test of the plugin and says which passed, failed or were skipped; exits 1 when one failed.
# usage: RIME_PREFIX=<LIBRIME_PREFIX> [RIME_RPATH=<DIRS>] [JIT_PREFIX=<LIBRIME_PREFIX>] [JIT_RPATH=<DIRS>] \
#          bash tests/run.sh <RIME_ICE_CLONE> <MODEL>
#   RIME_PREFIX      a librime with librime-lua (its include/ and lib/); RIME_RPATH: where its other libraries are,
#                    if not on its own rpath
#   JIT_PREFIX       a librime whose librime-lua is built against LuaJIT; without it tests/luajit.sh is skipped
#   <RIME_ICE_CLONE> a clone of rime-ice (made when it is not there)
#   <MODEL>          a model file, such as models/pinyinlm-4x384-ngram.safetensors
# Needs gcc, lua (5.4), pixi (for Lua 5.5) and Rime's shared data in /usr/share/rime-data. tests/opencc_layer.sh
# also needs Luna Pinyin there and OpenCC's t2s.json with its dictionaries in /usr/share/opencc, and is skipped
# without them. Everything is made in a temporary directory, removed at the end.
H=$(cd "$(dirname "$0")/.." && pwd)
P=$H/plugin # the plugin's Lua files
E=$H/eval # setup_user.sh and the driver
[ $# = 2 ] && [ -n "$RIME_PREFIX" ] || { sed -n 3,4p "$0"; exit 2; }
M=$(realpath "$2")
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
bash "$E/setup_user.sh" "$1" "$T/user" sentence_maker "$M" > "$T/setup.log" 2>&1 || { cat "$T/setup.log"; echo "FAIL: setup_user.sh"; exit 1; }
Y=$T/user/rime_ice.custom.yaml
pass=0; fail=0; skip=0
t() { # NAME COMMAND...: runs one test with a closed standard input
  local name=$1; shift
  if "$@" > "$T/$name.log" 2>&1 < /dev/null; then pass=$((pass + 1)); echo "ok    $name"
  else fail=$((fail + 1)); echo "FAIL  $name"; sed 's/^/      /' "$T/$name.log" | tail -20; fi
}
skipped() { skip=$((skip + 1)); echo "skip  $1: $2"; }
t install_files bash "$H/tests/install_files.sh"
t resolve lua "$H/tests/resolve.lua" "$P"
t chain lua "$H/tests/chain.lua" "$P" "$M"
if command -v pixi > /dev/null; then t lua55 sh "$H/tests/lua55.sh" "$P"; else skipped lua55 "no pixi"; fi
for name in lesser_reading long_input model_missing sync_after_session backspace_undo install; do
  [ -f "$H/tests/$name.sh" ] && t $name bash "$H/tests/$name.sh" "$T/user" "$Y"
done
if [ -n "$JIT_PREFIX" ]; then t luajit bash "$H/tests/luajit.sh" "$T/user" "$Y" "$JIT_PREFIX" $JIT_RPATH
else skipped luajit "JIT_PREFIX is not set"; fi
S=/usr/share/rime-data; O=/usr/share/opencc
if [ -f $S/luna_pinyin_simp.schema.yaml ] && [ -f $O/t2s.json ] && [ -f $O/TSCharacters.ocd2 ] && [ -f $O/TSPhrases.ocd2 ]; then
  mkdir -p "$T/luna/opencc"
  cp $O/t2s.json $O/TSCharacters.ocd2 $O/TSPhrases.ocd2 "$T/luna/opencc/"
  printf 'patch:\n  schema_list:\n    - schema: luna_pinyin_simp\n' > "$T/luna/default.custom.yaml"
  printf 'patch:\n  engine/translators/@before 0: lua_translator@*sentence_maker\n  engine/filters/@before 0: lua_filter@*sentence_maker*rank\n  sentence_maker/model: %s\n  sentence_maker/opencc: t2s.json\n' "$M" > "$T/luna.yaml"
  t opencc_layer bash "$H/tests/opencc_layer.sh" "$T/luna" "$T/luna.yaml"
else skipped opencc_layer "no Luna Pinyin in $S or no t2s.json in $O"; fi
echo "$pass passed, $fail failed, $skip skipped"
[ $fail = 0 ]
