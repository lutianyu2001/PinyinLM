#!/bin/sh
# usage: run_eval.sh USER_DIR CASES.tsv LOG — types every case's keys into Rime (one key at a time, so the
# sentence maker runs on every prefix, as when typing), contexts from CASES; the sentence maker logs
# input<TAB>sentence<TAB>ms<TAB>model steps<TAB>lattice ms<TAB>context<TAB>background steps per call (with the
# word ranking filter also ranking ms, including the background steps, and ranking steps). The Lua files are
# refreshed from this directory first.
set -e
here=$(cd "$(dirname "$0")" && pwd)
cp "$here/charmodel.lua" "$here/sentence_maker.lua" "$1/lua/"
rm -f "$3"
cut -f1 "$2" | SENTENCE_MAKER_CASES="$2" SENTENCE_MAKER_LOG="$3" "$here/driver" "$1" rime_ice 1 > /dev/null 2>&1
