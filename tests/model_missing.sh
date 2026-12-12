#!/bin/bash
# When the model file cannot be loaded, every input's only candidate must be the plugin's message (no candidate of
# the engine's own), and with the right path the message must not appear. Runs the real engine through the driver
# in eval/ on three inputs. usage: bash tests/model_missing.sh USER_DIR YAML
#   USER_DIR  a rime-ice user directory
#   YAML      a patch that sets up PinyinLM with a model that exists
set -e
H=$(cd "$(dirname "$0")/.." && pwd)
U=${1:?usage: model_missing.sh USER_DIR YAML}; Y=${2:?usage: model_missing.sh USER_DIR YAML}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
run() { # NAME YAML-FILE -> $T/NAME.out
  local d=$T/$1; cp -a "$U" $d; rm -rf $d/*.userdb $d/sync; mkdir -p $d/lua
  cp "$2" $d/rime_ice.custom.yaml; cp $H/plugin/sentence_maker.lua $H/plugin/charmodel.lua $d/lua/
  printf 'nihao\t\njintiantianqibucuo\t\nwo\t\n' | SENTENCE_MAKER_CONTEXT_PROPERTY=1 $H/eval/driver $d rime_ice 5 > $T/$1.out 2> $T/$1.err < /dev/stdin
}
sed 's#^\(  sentence_maker/model:\).*#\1 /nonexistent/model.safetensors#' "$Y" > $T/bad.yaml
run bad $T/bad.yaml; run good "$Y"
bad=0
n=$(grep -c '^  [0-9]' $T/bad.out || true); m=$(grep -c 'PinyinLM 未加载' $T/bad.out || true)
[ "$n" = 3 ] && [ "$m" = 3 ] || { echo "FAIL: with a missing model, $n candidates and $m messages for 3 inputs (expected 3 and 3)"; cat $T/bad.out; bad=1; }
grep -q '/nonexistent/model.safetensors' $T/bad.out || { echo "FAIL: the message does not name the file"; bad=1; }
g=$(grep -c 'PinyinLM 未加载' $T/good.out || true); k=$(grep -c '^  [0-9]' $T/good.out || true)
[ "$g" = 0 ] && [ "$k" -gt 3 ] || { echo "FAIL: with the model, $g messages and $k candidates"; bad=1; }
[ $bad = 0 ] && echo "model_missing: ok (missing model: 3 inputs, 3 candidates, all the message; with the model: $k candidates, no message)"
exit $bad
