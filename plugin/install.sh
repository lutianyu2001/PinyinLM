#!/bin/sh
# Installs PinyinLM into a Rime user directory on Linux or macOS, or takes it out again (on Windows: install.cmd).
# usage: sh plugin/install.sh [--user-dir <DIR>] [--schema <NAME|FILE>] [--model default|12x512|<FILE>] [--lang en|zh]
#        sh plugin/install.sh --uninstall [--user-dir <DIR>]
# Written for POSIX sh; bash, dash, zsh and busybox sh run it.
#   --user-dir  the Rime user directory; found by itself when exactly one of the usual ones exists
#   --schema    the schema to add PinyinLM to: its id, or the path of its <NAME>.schema.yaml. Without it: the only
#               schema in use, or with several the one chosen from the list this script shows (the schemas in use,
#               then the others it finds), where it recommends the pinyin schema used last, else the first pinyin
#               one. Without a terminal to ask on, several schemas need `--schema`.
#   --model     the model: `default` (the 4x384 model with the n-gram table, also without `--model`), `12x512` (the
#               12x512 model, for a frontend whose librime-lua is built against LuaJIT), or a model file
#   --lang      the language of the messages; default: Chinese where the system's language is, else English
# Copies the plugin's Lua files into <DIR>/lua and the model into <DIR>, adds its settings to
# <DIR>/<NAME>.custom.yaml between two marker lines, keeping what the file already holds, and makes <NAME> the
# selected schema (user.yaml), adding it to the schemas in use (default.custom.yaml, between the same marker
# lines) when it is not among them. Running it again brings an installation up to date. What it did is listed in
# <DIR>/pinyinlm.installed, which `--uninstall` reads to undo exactly that. Redeploy Rime afterwards.
# It warns when the Rime installed here has no librime-lua, which the plugin runs on (`RIME_LIB_DIR` names the
# directory of Rime's library when it is not a usual one).
# zsh splits words and expands patterns as sh does only when told to
# shellcheck disable=SC1111 # the quotation marks of the Chinese messages
if [ -n "${ZSH_VERSION:-}" ]; then emulate sh; fi
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL=$HERE/../models/pinyinlm-4x384-ngram.safetensors
BIG_MODEL=$HERE/../models/pinyinlm-12x512.safetensors
SHARED=${RIME_SHARED_DATA:-/usr/share/rime-data} # Rime's shared data, where the schemas a distribution ships are
BEGIN='  # >>> PinyinLM >>>'
END='  # <<< PinyinLM <<<'
TAB=$(printf '\t')
dir='' schema='' model='' uninstall=0 lang=''
usage() { sed -n 3,4p "$0" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case $1 in
  --user-dir) [ $# -ge 2 ] || usage; dir=$2; shift 2 ;;
  --schema) [ $# -ge 2 ] || usage; schema=$2; shift 2 ;;
  --model) [ $# -ge 2 ] || usage; model=$2; shift 2 ;;
  --lang) [ $# -ge 2 ] || usage; lang=$2; shift 2 ;;
  --uninstall) uninstall=1; shift ;;
  *) usage ;;
  esac
done

# the messages' language: the system's, read from the locale (on macOS, where a terminal may leave it unset, from
# the system's settings)
if [ -z "$lang" ]; then
  lang=${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}
  if [ -z "$lang" ] || [ "$lang" = C ] || [ "$lang" = POSIX ]; then
    lang=$(defaults read -g AppleLocale 2> /dev/null || true)
  fi
fi
case $lang in zh*) zh=1 ;; *) zh=0 ;; esac
say() { # EN ZH [ARG...]: prints the message in the user's language, a printf format, with no line end
  if [ $zh = 1 ]; then say_format=$2; else say_format=$1; fi
  shift 2
  # shellcheck disable=SC2059
  printf "$say_format" "$@"
}
line() { say "$@"; echo; }
die() { line "$@" >&2; exit 1; }
# the columns a text takes in a terminal, into `width`: counted on its UTF-8 bytes, where the lead bytes of CJK,
# kana, Hangul, full-width forms and emoji count two columns and continuation bytes none
disp_width() {
  width=$(($(printf '%s' "$1" | LC_ALL=C tr -d '\200-\277' | wc -c) +
    $(printf '%s' "$1" | LC_ALL=C tr -cd '\343-\355\357-\364' | wc -c)))
}
count() { echo $#; }

if [ -z "$dir" ]; then
  # Fcitx5 (on macOS too), IBus, Fcitx 4, Squirrel
  set -- "$HOME/.local/share/fcitx5/rime" "$HOME/.config/ibus/rime" "$HOME/.config/fcitx/rime" "$HOME/Library/Rime"
  found=0
  for d in "$@"; do
    if [ -d "$d" ]; then found=$((found + 1)); dir=$d; fi
  done
  [ $found -gt 0 ] || die "No Rime user directory found. Name it with \`--user-dir <DIR>\`." \
    "没找到 Rime 用户目录，请用 \`--user-dir <目录>\` 指定"
  if [ $found -gt 1 ]; then
    for d in "$@"; do
      if [ -d "$d" ]; then printf '  %s\n' "$d" >&2; fi
    done
    die "Several Rime user directories, listed above. Choose one with \`--user-dir <DIR>\`." \
      "找到上面这几个 Rime 用户目录，请用 \`--user-dir <目录>\` 选一个"
  fi
fi
[ -d "$dir" ] || die '"%s" is not a directory' '“%s”不是目录' "$dir"
list=$dir/pinyinlm.installed
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

# the schema that user.yaml names as selected, as written there (`''` when it names none)
selected_raw() {
  [ -f "$dir/user.yaml" ] || return 0
  sed -n 's/^[[:space:]]*previously_selected_schema:[[:space:]]*//p' "$dir/user.yaml" | tr -d '\r' | head -n 1
}
# writes `VALUE` as the selected schema where user.yaml already names one, keeping the line's indent and line end
select_schema() { # VALUE
  awk -v BINMODE=3 -v v="$1" '{
    if (!done && match($0, /^[[:space:]]*previously_selected_schema:[[:space:]]*/)) {
      cr = ($0 ~ /\r$/) ? "\r" : ""; $0 = substr($0, 1, RLENGTH) v cr; done = 1
    }
    print
  }' "$dir/user.yaml" > "$tmp/user"
  cp "$tmp/user" "$dir/user.yaml"
}
# takes the settings between the marker lines out of a patch file; removes a file this script made once it is empty
unpatch() { # FILE MADE(0|1)
  [ -f "$1" ] || return 0
  awk -v BINMODE=3 -v b="$BEGIN" -v e="$END" '$0 == b { skip = 1; next } $0 == e { skip = 0; next } !skip' "$1" > "$tmp/without"
  if [ "$2" = 1 ] && [ "$(cat "$tmp/without")" = "patch:" ]; then rm "$1"; else cp "$tmp/without" "$1"; fi
}
# undoes what the list names: files, the settings, the selected schema (while it is still the one set here), a lua
# directory this script made
remove_listed() {
  [ -f "$list" ] || return 0
  while IFS=$TAB read -r kind what old; do
    case $kind in
    file) rm -f "$dir/$what" ;;
    patched) unpatch "$dir/$what" 0 ;;
    made) unpatch "$dir/$what" 1 ;;
    selected) if [ "$(selected_raw)" = "$what" ]; then select_schema "$old"; fi ;;
    esac
  done < "$list"
  if grep -qx "madedir${TAB}lua" "$list"; then rmdir "$dir/lua" 2> /dev/null || true; fi
  rm "$list"
}

if [ $uninstall = 1 ]; then
  [ -f "$list" ] || die 'PinyinLM is not installed in "%s"' '“%s”里没有装 PinyinLM' "$dir"
  remove_listed
  line 'PinyinLM removed from "%s". Redeploy Rime.' '已从“%s”卸载 PinyinLM，请重新部署 Rime' "$dir"
  exit 0
fi

# where a schema's own file is: the user directory, what the engine built there, the shared data
schema_file() ( # NAME
  for f in "$dir/$1.schema.yaml" "$dir/build/$1.schema.yaml" "$SHARED/$1.schema.yaml"; do
    if [ -f "$f" ]; then echo "$f"; return 0; fi
  done
  return 0
)
schema_name() ( # NAME: the name the schema shows, `''` when its file is not found
  f=$(schema_file "$1")
  [ -n "$f" ] || return 0
  sed -n 's/^  name:[[:space:]]*//p' "$f" | tr -d '"'"'"'\r' | head -n 1
)
# a full pinyin schema, as far as its id and name tell: PinyinLM reads full pinyin, not double pinyin or other codes
is_pinyin() ( # NAME
  t="$1 $(schema_name "$1")"
  case $t in *double_pinyin* | *双拼* | *terra_pinyin* | *地球拼音* | *radical* | *拆字*) return 1 ;; esac
  case $t in *pinyin* | *拼音* | *rime_ice* | *luna* | *全拼*) return 0 ;; esac
  return 1
)

last=$(selected_raw | tr -d '"'"'")
# the schemas in use, their ids with a space after each: the list the engine built, else the user's patch of it,
# else the default's
schemas=''
for f in "$dir/build/default.yaml" "$dir/default.custom.yaml" "$dir/default.yaml" "$SHARED/default.yaml"; do
  [ -f "$f" ] || continue
  schemas=$(tr -d '\r' < "$f" |
    sed -n 's/^[[:space:]]*-[[:space:]]*{\{0,1\}[[:space:]]*schema:[[:space:]]*\([A-Za-z0-9_.-]\{1,\}\).*/\1/p' | tr '\n' ' ')
  [ -z "$schemas" ] || break
done
# shellcheck disable=SC2086
used=$(count $schemas)
in_use() { # NAME
  case " $schemas" in *" $1 "*) return 0 ;; esac
  return 1
}
# `--schema` may give the schema's file: its id is the file's name
case $schema in */* | *\\* | *.schema.yaml) schema=${schema##*[/\\]}; schema=${schema%.schema.yaml} ;; esac
if [ -z "$schema" ]; then
  # the other schemas found: a schema file in the user directory or the shared data, not in use
  others=''
  for f in "$dir"/*.schema.yaml "$SHARED"/*.schema.yaml; do
    [ -f "$f" ] || continue
    s=$(basename "$f" .schema.yaml)
    case $s in '' | *[!A-Za-z0-9_.-]*) continue ;; esac
    case " $others" in *" $s "*) continue ;; esac
    in_use "$s" || others="$others$s "
  done
  all=$schemas$others
  [ -n "$all" ] || die "No schema found in \"%s\". Name one with \`--schema <NAME>\`." \
    "“%s”里没找到输入方案，请用 \`--schema <方案>\` 指定" "$dir"
  recommended=''
  if [ -n "$last" ] && is_pinyin "$last"; then recommended=$last
  else
    for s in $all; do
      if is_pinyin "$s"; then recommended=$s; break; fi
    done
  fi
  if [ "$used" = 1 ]; then schema=${schemas% }
  elif [ -t 0 ] && [ -t 1 ]; then
    line 'PinyinLM works with pinyin schemas only.\nThe schemas in "%s":\n' \
      'PinyinLM 只能装在拼音方案上。\n“%s”里的方案：\n' "$dir"
    # in each group the recommended schema comes first and the one selected now second
    front() { # NAME...
      for s in "$@"; do if [ "$s" = "$recommended" ]; then printf '%s ' "$s"; fi; done
      for s in "$@"; do if [ "$s" = "$last" ] && [ "$s" != "$recommended" ]; then printf '%s ' "$s"; fi; done
      for s in "$@"; do if [ "$s" != "$recommended" ] && [ "$s" != "$last" ]; then printf '%s ' "$s"; fi; done
    }
    # shellcheck disable=SC2086
    all=$(front $schemas)$(front $others)
    # a row: its marks ("*" the recommended one, ">" the one selected now), its number, its id and its name, each
    # column padded to its widest cell; the marks are explained under the list
    n=0 default='' wide=0 wname=0 legend=''
    : > "$tmp/rows"
    for s in $all; do
      if [ ${#s} -gt "$wide" ]; then wide=${#s}; fi
      shown=$(schema_name "$s"); disp_width "$shown"
      if [ "$width" -gt "$wname" ]; then wname=$width; fi
      mark=' '
      if [ "$s" = "$recommended" ]; then default=$((n + 1)); mark='*'; fi
      if [ "$s" = "$last" ]; then mark="$mark>"; else mark="$mark "; fi
      n=$((n + 1))
      printf '%s\t%s\n' "$mark" "$shown" >> "$tmp/rows"
    done
    total=$n
    # a rule as wide as the rows, under each group's heading
    rule=$(printf "%$((wide + wname + 9))s" '' | tr ' ' '-')
    n=0
    for s in $all; do
      if [ $n = 0 ] && [ "$used" -gt 0 ]; then line 'In use' '已启用'; printf '%s\n' "$rule"; fi
      if [ $n = "$used" ]; then
        if [ $n -gt 0 ]; then echo; fi
        line 'Not in use' '未启用'; printf '%s\n' "$rule"
      fi
      n=$((n + 1))
      row=$(sed -n "${n}p" "$tmp/rows")
      printf "%s %2d  %-${wide}s  %s\n" "${row%%"$TAB"*}" $n "$s" "${row#*"$TAB"}"
    done
    if [ -n "$default" ]; then legend=$(say '"*": recommended' '"*"：推荐'); fi
    if [ -n "$last" ]; then legend="${legend:+$legend   }$(say '">": current' '">"：当前')"; fi
    if [ -n "$legend" ]; then printf '\n%s\n' "$legend"; fi
    if [ -n "$default" ]; then say 'Install into which one? Number [%s]: ' '装到哪个方案？输入编号 [%s]：' "$default"
    else say 'Install into which one? Number: ' '装到哪个方案？输入编号：'; fi
    read -r choice
    choice=${choice:-$default}
    case $choice in '' | *[!0-9]*) choice=0 ;; esac
    if [ "$choice" -lt 1 ] || [ "$choice" -gt "$total" ]; then die 'No such number.' '没有这个编号'; fi
    # shellcheck disable=SC2086
    set -- $all
    shift $((choice - 1)); schema=$1
  else die "Several schemas in \"%s\". Name one with \`--schema <NAME>\`." "“%s”里有多个方案，请用 \`--schema <方案>\` 指定" "$dir"
  fi
fi
# a schema not in use is added to the list of schemas, also one an earlier run added (its list entry says so)
enable=0
if [ "$used" -gt 0 ] && ! in_use "$schema"; then enable=1; fi
if [ -f "$list" ] && grep -qx "enabled	$schema" "$list"; then enable=1; fi
case $model in '' | default) model=$MODEL ;; 12x512) model=$BIG_MODEL ;; esac
[ -f "$model" ] || die 'No model file "%s"' '找不到模型文件“%s”' "$model"
yaml=$schema.custom.yaml
name=$(basename "$model")

# what the patch file holds besides an earlier installation's settings must leave room for ours
rest=$tmp/rest
: > "$rest"
if [ -f "$dir/$yaml" ]; then
  awk -v BINMODE=3 -v b="$BEGIN" -v e="$END" '$0 == b { skip = 1; next } $0 == e { skip = 0; next } !skip' "$dir/$yaml" > "$rest"
  grep -qE '^patch:[[:space:]]*(#.*)?$' "$rest" ||
    die "\"%s\" has no line \`patch:\`. Add the settings by hand: README, Manually." \
      "“%s”里没有 \`patch:\` 这一行，请照 README 的手动安装一节自己加" "$dir/$yaml"
  if grep -nE "^[[:space:]]+[\"']?(engine/translators/@before 0|engine/filters/@next|pin_cand_filter|sentence_maker/model)[\"']?[[:space:]]*:" "$rest" >&2; then
    die '"%s" already has the settings above. Merge them by hand: README, Manually.' \
      '“%s”里已经有上面这些设置，请照 README 的手动安装一节自己合并' "$dir/$yaml"
  fi
fi

# the schema's own file tells whether it pins candidates before the sentence (rime-ice does)
pin=''
sf=$(schema_file "$schema")
if [ -n "$sf" ] && grep -q '^pin_cand_filter:' "$sf"; then pin='  pin_cand_filter: []'; fi
# the new patch file is made in full before anything in the directory changes
printf '%s\n' "$BEGIN" '  engine/translators/@before 0: lua_translator@*sentence_maker' \
  '  engine/filters/@next: lua_filter@*sentence_maker*rank' ${pin:+"$pin"} "  sentence_maker/model: $name" "$END" > "$tmp/block"
if [ -s "$rest" ]; then
  awk -v BINMODE=3 -v block="$tmp/block" '{ print }
    !done && /^patch:[[:space:]]*(#.*)?$/ { while ((getline line < block) > 0) print line; done = 1 }' "$rest" > "$tmp/new"
else
  { echo 'patch:'; cat "$tmp/block"; } > "$tmp/new"
fi
grep -q '^  sentence_maker/model: ' "$tmp/new" || die 'Could not write the settings into "%s"' '写不进“%s”' "$dir/$yaml"

# the list of schemas with this one added: appended through a patch, or put into the list the user's patch sets
dyaml=default.custom.yaml
if [ $enable = 1 ]; then
  : > "$tmp/drest"
  if [ -f "$dir/$dyaml" ]; then
    awk -v BINMODE=3 -v b="$BEGIN" -v e="$END" '$0 == b { skip = 1; next } $0 == e { skip = 0; next } !skip' "$dir/$dyaml" > "$tmp/drest"
  fi
  if [ ! -s "$tmp/drest" ]; then
    printf '%s\n' 'patch:' "$BEGIN" '  schema_list/+:' "    - schema: $schema" "$END" > "$tmp/dnew"
  elif grep -qE '^  schema_list:[[:space:]]*(#.*)?$' "$tmp/drest"; then
    awk -v BINMODE=3 -v b="$BEGIN" -v e="$END" -v s="$schema" '
      hold != "" { pad = $0; sub(/-.*/, "", pad); if ($0 !~ /^[[:space:]]*-/) pad = "    "
                   print hold; print b; print pad "- schema: " s; print e; hold = "" }
      !done && /^  schema_list:[[:space:]]*(#.*)?\r?$/ { hold = $0; done = 1; next }
      { print }
      END { if (hold != "") { print hold; print b; print "    - schema: " s; print e } }' "$tmp/drest" > "$tmp/dnew"
  elif grep -qE '^patch:[[:space:]]*(#.*)?$' "$tmp/drest"; then
    printf '%s\n' "$BEGIN" '  schema_list/+:' "    - schema: $schema" "$END" > "$tmp/dblock"
    awk -v BINMODE=3 -v block="$tmp/dblock" '{ print }
      !done && /^patch:[[:space:]]*(#.*)?$/ { while ((getline line < block) > 0) print line; done = 1 }' "$tmp/drest" > "$tmp/dnew"
  else
    die "\"%s\" has no line \`patch:\`. Add %s to its \`schema_list\` by hand, or choose a schema in use." \
      "“%s”里没有 \`patch:\` 这一行，请自己把 %s 加进 \`schema_list\`，或者选一个已启用的方案" "$dir/$dyaml" "$schema"
  fi
  grep -q -- "- schema: $schema" "$tmp/dnew" || die 'Could not write the settings into "%s"' '写不进“%s”' "$dir/$dyaml"
fi

# whether Rime's library is found here and has no librime-lua, neither built in nor as a plugin beside it. Its class
# names stay in the compiled file.
lacks_lua() {
  if [ -n "${RIME_LIB_DIR:-}" ]; then set -- "$RIME_LIB_DIR"
  else
    set -- '/Library/Input Methods/Squirrel.app/Contents/Frameworks' "$HOME/Library/fcitx5/lib/fcitx5" \
      /usr/lib /usr/lib64 /usr/lib/*-linux-* /usr/local/lib /usr/local/lib64
  fi
  lacks=1
  for d in "$@"; do
    for f in "$d/librime.so.1" "$d/librime.so" "$d/librime.1.dylib" "$d"/rime-plugins/*; do
      [ -f "$f" ] || continue
      if LC_ALL=C grep -q LuaTranslator "$f"; then return 1; fi
      lacks=0
    done
  done
  return $lacks
}

how() { # FILE: `made`, when this script made the file (now or in an earlier run), else `patched`
  if [ ! -f "$dir/$1" ] || { [ -f "$list" ] && grep -qx "made	$1" "$list"; }; then echo made; else echo patched; fi
}
made=$(how "$yaml"); dmade=$(how "$dyaml")
madedir=0
if [ ! -d "$dir/lua" ] || { [ -f "$list" ] && grep -qx "madedir${TAB}lua" "$list"; }; then madedir=1; fi
remove_listed
was=$(selected_raw)
mkdir -p "$dir/lua"
# charmodel_jit.lua is the model's code the plugin loads under LuaJIT
{
  for f in sentence_maker.lua charmodel.lua charmodel_jit.lua; do cp "$HERE/$f" "$dir/lua/$f"; printf 'file\tlua/%s\n' "$f"; done
  cp "$model" "$dir/$name"
  printf 'file\t%s\nfile\t%s.cache\n%s\t%s\n' "$name" "$name" "$made" "$yaml"
  [ $madedir = 1 ] && printf 'madedir\tlua\n'
  [ $enable = 1 ] && printf '%s\t%s\nenabled\t%s\n' "$dmade" "$dyaml" "$schema"
  # the schema becomes the selected one where user.yaml names another
  if [ -n "$was" ] && [ "$(printf '%s' "$was" | tr -d '"'"'")" != "$schema" ]; then
    select_schema "$schema"; printf 'selected\t%s\t%s\n' "$schema" "$was"
  fi
} > "$list"
cp "$tmp/new" "$dir/$yaml"
[ $enable = 0 ] || cp "$tmp/dnew" "$dir/$dyaml"
shown=$(schema_name "$schema")
[ -z "$shown" ] || shown=$(say ' (%s)' '（%s）' "$shown")
line 'PinyinLM installed for the schema %s%s, in "%s".' '已把 PinyinLM 装到方案 %s%s，目录“%s”' "$schema" "$shown" "$dir"
if [ $enable = 1 ]; then line 'Added %s to the schemas in use.' '已启用 %s' "$schema"; fi
if grep -q '^selected	' "$list"; then line 'Switched to %s.' '已切换到 %s' "$schema"; fi
if lacks_lua; then
  {
    say 'Warning: your Rime has no librime-lua, and PinyinLM does not work without it. ' \
      '警告：你的 Rime 没有 librime-lua，PinyinLM 无法工作。'
    if [ "$(uname)" = Darwin ]; then line 'Update your input method first.' '请先更新输入法'
    elif command -v apt > /dev/null; then line "Install it first: \`%s\`" "请先安装：\`%s\`" 'sudo apt install librime-plugin-lua'
    elif command -v dnf > /dev/null; then line "Install it first: \`%s\`" "请先安装：\`%s\`" 'sudo dnf install librime-lua'
    else line 'Install it first.' '请先安装'; fi
  } >&2
fi
line 'Redeploy Rime.' '请重新部署 Rime'
