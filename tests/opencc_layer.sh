#!/bin/bash
# sentence_maker/opencc on Luna Pinyin's simplified schema, whose dictionary is in traditional characters: with the
# option the top candidate of three web test cases is the target, without it none is (the model reads traditional
# words as unknown ones), and a configuration that cannot be loaded leaves typing working and logs an error. Runs the
# real engine through the driver in eval/. usage: bash tests/opencc_layer.sh USER_DIR YAML
#   USER_DIR  a user directory with luna_pinyin_simp deployed
#   YAML      a patch for luna_pinyin_simp that sets up PinyinLM with sentence_maker/opencc: t2s.json
#            
set -e
H=$(cd "$(dirname "$0")/.." && pwd)
U=${1:?usage: opencc_layer.sh USER_DIR YAML}; Y=${2:?usage: opencc_layer.sh USER_DIR YAML}
grep -q '^  sentence_maker/opencc:' "$Y" || { echo "FAIL: $Y sets no sentence_maker/opencc"; exit 1; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
# keys, context, target: the first 100 web test cases' 2nd, 14th and 25th of those right with the option
cat > $T/cases.tsv <<'EOF'
baidengzhengfuxiwangyiqiangyingzitai	据介绍,该项提案涉及范围之广凸显出,	拜登政府希望以强硬姿态
chongfenfahuidangjianyinlingzuoyong	加完善的垃圾处理方法,最大程度减少垃圾运输中的二次污染;三是要继续发挥国企担当,	充分发挥党建引领作用
zaixianqianshuhuiyijueyi	监事会会议,协会/校友会/基金会的理事会会议;业主代表会议等,一键群发会议通知、	在线签署会议决议
EOF
run() { # NAME YAML-FILE -> $T/NAME.top (one top candidate a line), $T/NAME.err
  local d=$T/$1; cp -a "$U" $d; rm -rf $d/*.userdb $d/sync; mkdir -p $d/lua
  cp "$2" $d/luna_pinyin_simp.custom.yaml; cp $H/plugin/sentence_maker.lua $H/plugin/charmodel.lua $d/lua/
  cut -f1,2 $T/cases.tsv | SENTENCE_MAKER_CONTEXT_PROPERTY=1 $H/eval/driver $d luna_pinyin_simp 1 > $T/$1.out 2> $T/$1.err
  grep '^  0 ' $T/$1.out | cut -c5- | cut -f1 > $T/$1.top
}
grep -v '^  sentence_maker/opencc:' "$Y" > $T/plain.yaml
sed 's#^\(  sentence_maker/opencc:\).*#\1 nonexistent_config.json#' "$Y" > $T/bad.yaml
run occ "$Y"; run plain $T/plain.yaml; run bad $T/bad.yaml
cut -f3 $T/cases.tsv > $T/target
bad=0
cmp -s $T/occ.top $T/target || { echo "FAIL: with the option the top candidates are not the targets"; paste $T/occ.top $T/target; bad=1; }
same=$(paste $T/plain.top $T/target | awk -F'\t' '$1 == $2' | wc -l)
[ "$same" = 0 ] || { echo "FAIL: without the option $same of 3 top candidates are the targets (the cases no longer test it)"; bad=1; }
[ "$(wc -l < $T/bad.top)" = 3 ] || { echo "FAIL: with a configuration that cannot be loaded, no candidates"; cat $T/bad.out; bad=1; }
grep -q 'OpenCC configuration nonexistent_config.json could not be loaded' $T/bad.err ||
  { echo "FAIL: a configuration that cannot be loaded is not logged"; bad=1; }
[ $bad = 0 ] && echo "opencc_layer: ok (with the option 3 of 3 targets on top, without it 0 of 3; a bad configuration logs and types)"
exit $bad
