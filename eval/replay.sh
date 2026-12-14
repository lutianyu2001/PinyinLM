#!/bin/sh
# usage: replay.sh USER_DIR [N] < inputs   (one key sequence per line, e.g. xiexienibangwogai; after a tab, the text
#        before the cursor, if any)
# Types each line into Rime one key at a time, as a user would, through the headless driver, and prints
# for every keystroke its time (ms, lattice included), the model states it computed (a pair computed at
# once counts pair_cost steps towards max_steps, so a keystroke may compute more states than the cap) and
# the sentence maker's sentence, then the first N candidates (default 5) after the last key. USER_DIR is a
# Rime user directory with the sentence maker installed (setup_user.sh ... sentence_maker MODEL); no window
# or input method is needed.
set -e
here=$(cd "$(dirname "$0")" && pwd)
log=$(mktemp)
trap 'rm -f "$log"' EXIT
while IFS= read -r keys; do
  [ -n "$keys" ] || continue
  : > "$log"
  menu=$(printf '%s\n' "$keys" | SENTENCE_MAKER_LOG="$log" SENTENCE_MAKER_CONTEXT_PROPERTY=1 \
    "$here/driver" "$1" rime_ice "${2:-5}" 2>/dev/null)
  printf '%-28s %7s %6s  %s\n' keys ms states sentence
  awk -F '\t' '{ printf "%-28s %7s %6s  %s\n", $1, $3, $4, ($2 == "" ? "-" : $2) }' "$log"
  printf '%s\n\n' "$menu" | sed 1d
done
