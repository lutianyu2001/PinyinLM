#!/bin/bash
# plugin/install.sh: installed into a rime-ice user directory without PinyinLM, the engine gives the candidates it
# gives with eval/setup_user.sh's own patch; a second run changes nothing; `--uninstall` leaves the directory as
# it was, also when the patch file held settings of the user's, which stay through both; and a patch file that already
# sets one of PinyinLM's settings is refused and left alone. Runs the real engine through the driver in eval/.
# usage: bash tests/install.sh USER_DIR YAML
#   USER_DIR  a rime-ice user directory
#   YAML      a patch that sets up PinyinLM with a model that exists (its `sentence_maker/model`: an absolute path)
set -e
H=$(cd "$(dirname "$0")/.." && pwd)
U=${1:?usage: install.sh USER_DIR YAML}; Y=${2:?usage: install.sh USER_DIR YAML}
M=$(sed -n 's/^  sentence_maker\/model: *//p' "$Y")
[ -f "$M" ] || { echo "FAIL: \"$Y\" names no model file"; exit 1; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
I="$H/plugin/install.sh"
fresh() { # NAME: a copy of `USER_DIR` without PinyinLM
  cp -a "$U" "$T/$1"; rm -rf "$T/$1"/*.userdb "$T/$1/sync" "$T/$1/lua/sentence_maker.lua" "$T/$1/lua/charmodel.lua" "$T/$1/lua/charmodel_jit.lua" "$T/$1/rime_ice.custom.yaml"
}
type_in() { # DIR -> stdout: the candidates of three inputs
  cp -a "$1" "$T/run"; printf 'nihao\t\njintiantianqibucuo\t\nquguangzhouwanba\t\n' |
    SENTENCE_MAKER_CONTEXT_PROPERTY=1 "$H/eval/driver" "$T/run" rime_ice 5 2> "$T/err"; rm -rf "$T/run"
}
bad=0
cp -a "$U" "$T/ref"; rm -rf "$T/ref"/*.userdb "$T/ref/sync"; mkdir -p "$T/ref/lua"
cp "$Y" "$T/ref/rime_ice.custom.yaml"; cp "$H/plugin/sentence_maker.lua" "$H/plugin/charmodel.lua" "$T/ref/lua/"
type_in "$T/ref" > "$T/ref.out"
[ "$(grep -c '^  [0-9]' "$T/ref.out")" -ge 3 ] || { echo "FAIL: no candidates with the patch given"; bad=1; }

fresh a; cp -a "$T/a" "$T/a0"
sh "$I" --user-dir "$T/a" --schema rime_ice --model "$M" > /dev/null < /dev/null
type_in "$T/a" > "$T/a.out"
cmp -s "$T/ref.out" "$T/a.out" || { echo "FAIL: the candidates after install.sh differ from the given patch's"; diff "$T/ref.out" "$T/a.out" | head; bad=1; }
grep -q '^  pin_cand_filter: \[\]$' "$T/a/rime_ice.custom.yaml" || { echo "FAIL: rime-ice's pinned candidates are not cleared"; bad=1; }
cp "$T/a/rime_ice.custom.yaml" "$T/first.yaml"
sh "$I" --user-dir "$T/a" --schema rime_ice --model "$M" > /dev/null < /dev/null
cmp -s "$T/first.yaml" "$T/a/rime_ice.custom.yaml" || { echo "FAIL: a second run changed the patch file"; bad=1; }
sh "$I" --uninstall --user-dir "$T/a" > /dev/null < /dev/null
diff -r "$T/a0" "$T/a" > "$T/diff" || { echo "FAIL: \`--uninstall\` left the directory changed"; head "$T/diff"; bad=1; }

fresh b; printf 'patch:\n  menu/page_size: 7\n' > "$T/b/rime_ice.custom.yaml"; cp -a "$T/b" "$T/b0"
sh "$I" --user-dir "$T/b" --schema rime_ice --model "$M" > /dev/null < /dev/null
grep -q '^  menu/page_size: 7$' "$T/b/rime_ice.custom.yaml" && grep -q '^  sentence_maker/model: ' "$T/b/rime_ice.custom.yaml" ||
  { echo "FAIL: the user's setting or PinyinLM's is missing from the patch file"; cat "$T/b/rime_ice.custom.yaml"; bad=1; }
type_in "$T/b" > "$T/b.out"
cmp -s "$T/ref.out" "$T/b.out" || { echo "FAIL: beside the user's setting the candidates differ"; diff "$T/ref.out" "$T/b.out" | head; bad=1; }
sh "$I" --uninstall --user-dir "$T/b" > /dev/null < /dev/null
diff -r "$T/b0" "$T/b" > "$T/diff" || { echo "FAIL: \`--uninstall\` changed a patch file with the user's settings"; head "$T/diff"; bad=1; }

fresh c; printf 'patch:\n  sentence_maker/model: other.safetensors\n' > "$T/c/rime_ice.custom.yaml"; cp -a "$T/c" "$T/c0"
if sh "$I" --user-dir "$T/c" --schema rime_ice --model "$M" > /dev/null 2>&1 < /dev/null; then echo "FAIL: a patch file that sets the model was accepted"; bad=1; fi
diff -r "$T/c0" "$T/c" > "$T/diff" || { echo "FAIL: a refused installation changed the directory"; head "$T/diff"; bad=1; }
[ $bad = 0 ] && echo "install: ok (the same candidates as the given patch; a second run and \`--uninstall\` leave nothing; a clash is refused)"
exit $bad
