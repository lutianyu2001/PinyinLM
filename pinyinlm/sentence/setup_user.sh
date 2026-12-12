#!/bin/sh
# usage: setup_user.sh RIME_ICE_GIT USER_DIR lattice_dump|sentence_maker [MODEL]
# A scratch Rime user directory: rime_ice as released at the commit evaluated (taken with git archive
# from RIME_ICE_GIT, a clone of rime-ice, cloned there first if missing; nothing of a user's own
# configuration), with the standard readings it lacks (standard-readings.tsv), words of lesser readings it
# lacks (lesser-reading-words.tsv) and one extra
# lua_translator, plus the headless driver next to this script (built with build_driver.sh when RIME_PREFIX
# is set).
# lattice_dump is appended to the translators. sentence_maker goes first, its word ranking filter after
# rime_ice's filters, and rime_ice's pinned candidates (pin_cand_filter) are cleared, as they would go
# before the sentence; nothing else of rime_ice is changed.
set -e
here=$(cd "$(dirname "$0")" && pwd)
rime_ice=ec9fcfc1da840902373c73ca82aa505d7bab2bdf # rime-ice of 2026-04-06
if [ ! -d "$1" ]; then
  git clone -q --filter=blob:none --no-checkout https://github.com/iDvel/rime-ice "$1"
fi
mkdir -p "$2"
git -C "$1" archive "$rime_ice" | (cd "$2" && tar xf -)
# the standard readings (通用规范汉字字典, 2013) rime_ice's dictionary lacks, and their syllables typed as
# written: ng (嗯), which rime_ice erases from its speller, and hng (哼), which it spells hang, heng and hong too
# (the keys of the test sets spell 嗯 ng)
cat "$here/standard-readings.tsv" >> "$2/cn_dicts/8105.dict.yaml"
# words that use a character's lesser reading, which rime_ice's dictionary lacks: the sentence maker charges
# such a character typed alone (LESSER_READING in sentence_maker.lua), not inside a word
cat "$here/lesser-reading-words.tsv" >> "$2/cn_dicts/base.dict.yaml"
sed -i -e '/^    - erase\/\^ng\$\/ /d' \
  -e 's#^\(    - derive/(\[qwrtypsdfg\)h\(jklzxcbnm\])(\[aeio\])ng\$/\$1ng/\)#\1\2#' "$2/rime_ice.schema.yaml"
case "$3" in
lattice_dump)
  cp "$here/lattice_dump.lua" "$2/lua/"
  cat > "$2/rime_ice.custom.yaml" <<YAML
patch:
  engine/translators/+:
    - lua_translator@*lattice_dump
YAML
  ;;
sentence_maker)
  cp "$here/charmodel.lua" "$here/sentence_maker.lua" "$2/lua/"
  cat > "$2/rime_ice.custom.yaml" <<YAML
patch:
  engine/translators/@before 0: lua_translator@*sentence_maker
  engine/filters/+:
    - lua_filter@*sentence_maker*rank
  pin_cand_filter: []
  sentence_maker/model: $4
YAML
  ;;
*) echo "unknown translator $3" >&2; exit 1 ;;
esac
# the driver, against the newest librime built here (RIME_PREFIX, with RIME_RPATH for its toolchain's libraries),
# never the system's: see build_driver.sh
if [ -n "$RIME_PREFIX" ]; then bash "$here/build_driver.sh" "$RIME_PREFIX" "$RIME_RPATH"
elif [ ! -x "$here/driver" ]; then echo "set RIME_PREFIX to the newest librime built here (build_driver.sh)" >&2; exit 1
fi
