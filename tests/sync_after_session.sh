#!/bin/bash
# A sync of the user data right after the session ends must succeed: input method frontends end every session
# and sync at once when they save (Fcitx5 does on each autosave), and a user dictionary the plugin still holds
# open then cannot be opened, so it is never synced. Types three inputs in one session of the real engine, ends
# the session, syncs, and checks that the engine logged no failure and wrote the schema's user dictionary
# snapshot into the sync directory. Builds its own small program against the librime the driver in
# eval/ was built for (driver.librime). usage: bash tests/sync_after_session.sh USER_DIR YAML
#   USER_DIR  a rime-ice user directory
#   YAML      a patch that sets up PinyinLM with a model that exists
# With LUA_DIR set, sentence_maker.lua and charmodel.lua are taken from that directory instead (to see the test
# fail on a copy without the fix).
set -e
H=$(cd "$(dirname "$0")/.." && pwd)
U=${1:?usage: sync_after_session.sh USER_DIR YAML}; Y=${2:?usage: sync_after_session.sh USER_DIR YAML}
L=${LUA_DIR:-$H/plugin}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
prefix=$(cut -f1 "$H/eval/driver.librime")
rpath=$(readelf -d "$H/eval/driver" | sed -n 's/.*rpath: \[\(.*\)\]/\1/p')
gcc -O1 -o $T/prog "$H/tests/sync_after_session.c" -I"$prefix/include" -L"$prefix/lib" -lrime -Wl,--disable-new-dtags,-rpath,"$rpath"
d=$T/user; cp -a "$U" $d; rm -rf $d/*.userdb $d/sync; mkdir -p $d/lua
cp "$Y" $d/rime_ice.custom.yaml; cp "$L/sentence_maker.lua" "$L/charmodel.lua" $d/lua/
printf 'nihao\njintiantianqibucuo\nwomenmingtianqukandianying\n' | $T/prog $d rime_ice > $T/out 2> $T/err < /dev/stdin
bad=0
n=$(wc -l < $T/out)
[ "$n" = 3 ] || { echo "FAIL: $n commits for 3 inputs"; bad=1; }
if grep -q 'PinyinLM 未加载' $T/out; then echo "FAIL: the model did not load, so the sentence maker did not run"; bad=1; fi
if grep -E 'LOCK|Error opening db|failed to (sync|back ?up)|error (opening|backing|sync)|failed synchroniz' $T/err; then
  echo "FAIL: the sync logged the lines above"; bad=1
fi
snap=$(ls $d/sync/*/rime_ice.userdb.txt 2> /dev/null || true)
[ -n "$snap" ] && [ -s "$snap" ] || { echo "FAIL: no snapshot of rime_ice's user dictionary in the sync directory"; bad=1; }
[ $bad = 0 ] && echo "sync_after_session: ok (3 inputs committed, synced with no error, snapshot written)"
[ $bad = 0 ] || { echo "--- the engine's log"; grep -v '^I' $T/err | tail -20; }
exit $bad
