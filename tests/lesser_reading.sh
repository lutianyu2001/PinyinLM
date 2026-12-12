#!/bin/bash
# A character typed with a lesser reading must not take a common character's place: after the context 就犹太人问题,
# the key xie must give 写 and not 解 (解 is read jie; the model, which does not see the keys, favours it after
# 问题), while 问题解决 typed wentijiejue stays as it is; with sentence_maker/reading_share set to 0 the charge is off
# and the two inputs must still give candidates. Runs the real engine through the driver in eval/.
# usage: bash tests/lesser_reading.sh USER_DIR YAML
#   USER_DIR  a rime-ice user directory
#   YAML      a patch that sets up PinyinLM with a model that exists
set -e
H=$(cd "$(dirname "$0")/.." && pwd)
U=${1:?usage: lesser_reading.sh USER_DIR YAML}; Y=${2:?usage: lesser_reading.sh USER_DIR YAML}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
run() { # NAME YAML-FILE -> $T/NAME.out
  local d=$T/$1; cp -a "$U" $d; rm -rf $d/*.userdb $d/sync; mkdir -p $d/lua
  cp "$2" $d/rime_ice.custom.yaml; cp $H/plugin/sentence_maker.lua $H/plugin/charmodel.lua $d/lua/
  printf 'xie\t就犹太人问题\nwentijiejue\t\n' | SENTENCE_MAKER_CONTEXT_PROPERTY=1 $H/eval/driver $d rime_ice 3 > $T/$1.out 2> $T/$1.err < /dev/stdin
}
{ cat "$Y"; echo "  sentence_maker/reading_share: 0"; } > $T/off.yaml
run on "$Y"; run off $T/off.yaml
bad=0
a=$(grep -m1 '^  [0-9]' $T/on.out); b=$(grep -m1 '^  [0-9]' $T/off.out)
case $a in *写*) ;; *) echo "FAIL: xie after 问题 gives: $a"; bad=1 ;; esac
grep -q '问题解决' $T/on.out || { echo "FAIL: wentijiejue lacks 问题解决 with the charge"; bad=1; }
grep -q '问题解决' $T/off.out || { echo "FAIL: wentijiejue lacks 问题解决 without the charge"; bad=1; }
[ $bad = 0 ] && echo "lesser_reading: ok (xie after 问题: with the charge$a, without it$b)"
exit $bad
