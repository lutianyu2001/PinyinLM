#!/bin/bash
# plugin/install.sh's work on files, without an engine, in a scratch home (Linux and macOS; on Windows:
# tests\install_files.cmd): it finds the user directory, installs for the schema `--schema` names by id or by file,
# and makes that schema the selected one; without a terminal it refuses to choose among several schemas; keeps a patch
# file and a user.yaml with CRLF line ends byte for byte through an installation and `--uninstall`; changes nothing
# on a second run; leaves no model behind when another one is installed; takes `--model default` and `12x512` for the
# repository's models; adds a schema not in use to the list of schemas, through a patch or into the list the user's patch sets,
# and takes it out again; refuses a patch file that already sets one of its settings; warns when Rime's library has no
# librime-lua, built in or as a plugin; and writes its messages in Chinese or English by the locale. usage: [SH=<SHELL>] bash tests/install_files.sh (<SHELL> runs the script;
# default: `sh`)
SH=${SH:-sh}
R=$(cd "$(dirname "$0")/.." && pwd); I="$R/plugin/install.sh"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
export HOME="$T/home" RIME_SHARED_DATA="$T/shared" LC_ALL=C; unset LANG LC_MESSAGES
U="$HOME/.local/share/fcitx5/rime"; bad=0
mkdir -p "$U" "$T/models"
fail() { echo "FAIL: $*"; bad=1; }
printf 'model' > "$T/models/a.safetensors"; printf 'model' > "$T/models/b.safetensors"
setup() { # LAST: a user directory with three schemas, `LAST` selected, files with CRLF line ends
  rm -rf "$U"; mkdir -p "$U"
  printf 'schema_list:\r\n  - schema: wubi86\r\n  - schema: double_pinyin  # x\r\n  - schema: rime_ice\r\n' > "$U/default.yaml"
  printf 'schema:\r\n  schema_id: rime_ice\r\n  name: 雾凇拼音\r\npin_cand_filter:\r\n  - x\r\n' > "$U/rime_ice.schema.yaml"
  printf 'schema:\r\n  schema_id: double_pinyin\r\n  name: 自然码双拼\r\n' > "$U/double_pinyin.schema.yaml"
  printf 'schema:\r\n  schema_id: wubi86\r\n  name: "五笔86"\r\n' > "$U/wubi86.schema.yaml"
  printf 'var:\r\n  previously_selected_schema: %s\r\n  x: 1\r\n' "$1" > "$U/user.yaml"
  printf 'patch:\r\n  menu/page_size: 7\r\n' > "$U/rime_ice.custom.yaml"
  rm -rf "$T/before"; cp -R "$U" "$T/before"
}
run() { $SH "$I" --model "$T/models/a.safetensors" "$@" < /dev/null; }

setup wubi86
if run > "$T/out" 2>&1; then fail "chose among several schemas without a terminal"; fi
grep -q -- '--schema' "$T/out" || fail "no word of \`--schema\`: $(cat "$T/out")"
diff -r "$T/before" "$U" > /dev/null || fail "a run without \`--schema\` changed the directory"
run --lang en --schema "$U/rime_ice.schema.yaml" > "$T/out" 2>&1 || fail "install: $(cat "$T/out")"
for f in lua/sentence_maker.lua lua/charmodel.lua lua/charmodel_jit.lua a.safetensors pinyinlm.installed; do [ -f "$U/$f" ] || fail "no $f"; done
grep -q 'menu/page_size: 7' "$U/rime_ice.custom.yaml" && grep -q '^  sentence_maker/model: a.safetensors$' "$U/rime_ice.custom.yaml" &&
  grep -q '^  pin_cand_filter: \[\]$' "$U/rime_ice.custom.yaml" || fail "the patch file of the schema named by its file"
printf 'var:\r\n  previously_selected_schema: rime_ice\r\n  x: 1\r\n' | cmp -s - "$U/user.yaml" || fail "rime_ice is not the selected schema"
grep -q "Switched to rime_ice" "$T/out" && grep -q '雾凇拼音' "$T/out" || fail "the English messages: $(cat "$T/out")"
cp "$U/rime_ice.custom.yaml" "$T/first"
run --schema rime_ice > /dev/null 2>&1; cmp -s "$T/first" "$U/rime_ice.custom.yaml" || fail "a second run changed the patch file"
$SH "$I" --model "$T/models/b.safetensors" --schema rime_ice > /dev/null 2>&1 < /dev/null
[ -f "$U/b.safetensors" ] && [ ! -f "$U/a.safetensors" ] || fail "another model"
for m in default 12x512; do
  $SH "$I" --model $m --schema rime_ice > "$T/out" 2>&1 < /dev/null || fail "\`--model $m\`: $(cat "$T/out")"
  [ ! -f "$U/b.safetensors" ] && [ "$(ls "$U"/*.safetensors | wc -l)" -eq 1 ] || fail "\`--model $m\` left $(ls "$U"/*.safetensors)"
done
[ -f "$U/pinyinlm-12x512.safetensors" ] || fail "\`--model 12x512\` installed $(ls "$U"/*.safetensors)"
$SH "$I" --uninstall > /dev/null 2>&1 < /dev/null
diff -r "$T/before" "$U" > "$T/diff" || fail "\`--uninstall\` left the directory changed: $(head -5 "$T/diff")"

setup rime_ice
LC_ALL=zh_CN.UTF-8 run --schema rime_ice > "$T/out" 2>&1 || fail "install with a Chinese locale"
grep -q "已把 PinyinLM 装到方案 rime_ice（雾凇拼音）" "$T/out" || fail "the Chinese messages: $(cat "$T/out")"
grep -q '已切换' "$T/out" && fail "switched although rime_ice was selected"
$SH "$I" --uninstall > /dev/null 2>&1 < /dev/null
diff -r "$T/before" "$U" > "$T/diff" || fail "\`--uninstall\` after a Chinese run: $(head -5 "$T/diff")"

for d in none 'patch:\r\n  menu/page_size: 5\r\n' 'patch:\r\n  schema_list:\r\n    - schema: wubi86\r\n    - schema: rime_ice\r\n  x: 1\r\n'; do
  setup rime_ice; printf 'schema:\r\n  schema_id: luna_pinyin\r\n  name: 朙月拼音\r\n' > "$U/luna_pinyin.schema.yaml"
  [ "$d" = none ] || printf "$d" > "$U/default.custom.yaml"
  rm -rf "$T/before"; cp -R "$U" "$T/before"
  run --lang en --schema luna_pinyin > "$T/out" 2>&1 || fail "install into a schema not in use: $(cat "$T/out")"
  grep -q -- '- schema: luna_pinyin' "$U/default.custom.yaml" && grep -q "Added luna_pinyin" "$T/out" || fail "luna_pinyin was not added to the list"
  grep -q "^  previously_selected_schema: luna_pinyin" "$U/user.yaml" || fail "luna_pinyin is not the selected schema"
  cp "$U/default.custom.yaml" "$T/first"
  run --schema luna_pinyin > /dev/null 2>&1; cmp -s "$T/first" "$U/default.custom.yaml" || fail "a second run changed default.custom.yaml"
  $SH "$I" --uninstall > /dev/null 2>&1 < /dev/null
  diff -r "$T/before" "$U" > "$T/diff" || fail "\`--uninstall\` after adding a schema: $(head -5 "$T/diff")"
done

setup rime_ice; printf 'patch:\r\n  sentence_maker/model: other\r\n' > "$U/rime_ice.custom.yaml"; cp "$U/rime_ice.custom.yaml" "$T/before/"
if run --schema rime_ice > /dev/null 2>&1; then fail "a patch file that sets the model was accepted"; fi
diff -r "$T/before" "$U" > /dev/null || fail "a refused run changed the directory"
setup rime_ice; mkdir -p "$T/lib/rime-plugins"
warned() { # LIBRARY PLUGIN: whether an installation warns, the two files holding these texts
  printf '\0%s\0' "$1" > "$T/lib/librime.so.1"; printf '\0%s\0' "$2" > "$T/lib/rime-plugins/librime-x.so"
  RIME_LIB_DIR="$T/lib" run --lang en --schema rime_ice > "$T/out" 2>&1 || fail "install: $(cat "$T/out")"
  grep -q 'no librime-lua' "$T/out"
}
warned Rime Octagram || fail "no warning for a Rime without librime-lua: $(cat "$T/out")"
[ -f "$U/lua/sentence_maker.lua" ] || fail "a Rime without librime-lua stopped the installation"
if warned N4rime13LuaTranslatorE Octagram; then fail "warned although librime-lua is built in"; fi
if warned Rime N4rime13LuaTranslatorE; then fail "warned although librime-lua is a plugin"; fi
rm -r "$T/lib"; mkdir "$T/lib"
RIME_LIB_DIR="$T/lib" run --lang en --schema rime_ice > "$T/out" 2>&1; if grep -q Warning "$T/out"; then fail "warned without a library to look at"; fi
[ $bad = 0 ] && echo "install_files: ok"
exit $bad
