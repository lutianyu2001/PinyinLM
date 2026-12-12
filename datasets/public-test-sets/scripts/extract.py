"""Cuts the cases of the six test sets out of the public source datasets as the locator tables say, which tell
where every case sits in its source and hold no text of it. build.py runs it.

A locator table is <LOCATORS_DIR>/<set>/<split>.tsv, a header and one row a case. The case id is a letter for
the set and six digits.
  web    id, doc, line, start, length
  long   id, doc, line, start, end, source
  word   id, kind, doc, line, start, length, word_start, word_length, key_start, key_end, source
  lccc   id, file, row, turn, line, start, length
  lmsys  id, file, row, conversation, turn, line, start, length
  chat   id, file, row, conversation, turn, line, start, length, kind, context_from
doc is the id column of FineWeb-2 (cmn_Hani, test_00000.parquet); file and row are a file of the dialogue dataset
and the conversation's row in it, from 0 (conversation is its conversation_hash in WildChat-1M and its
conversation_id in LMSYS-Chat-1M, checked when read); turn is the message's index in the conversation. line, start,
length and end count characters of the normalized text (see lines_of), line being the index of the line in the
document or message split at line breaks. source and kind are columns of the set's files that are no source text.
<LOCATORS_DIR>/<set>/fixes.tsv (id, field, start, length, text, reason) lists the places where a case differs from
the text cut out: characters start..start+length of the field are replaced by text. <LOCATORS_DIR>/<set>/texts.tsv
(id, field, text, reason) gives a field whole where it is not to be cut out: the contexts in which made-up details
stand for personal ones, so that no table says where in the source such a detail is. <LOCATORS_DIR>/sources.tsv
gives the size and SHA-256 of every source file the locators were made on, and where it is on the Hugging Face Hub
(repo, revision, path); fetch.py downloads them.

How a case is cut out:
  normalization   the document or message goes through OpenCC's t2s conversion as a whole, full-width ASCII forms
                  become half-width, the text is split at line breaks, runs of spaces become one space and each
                  line is stripped
  web sets        target = line[start:start+length], context = the 40 characters of the line before it;
                  long: the runs of Chinese characters in line[start:end] joined, context as above;
                  word: the sentence is line[start:start+length], the target its word_length characters
                  from word_start, the keys the sentence's keys from key_start to key_end, the context the
                  sentence's context and the sentence up to the word
  dialogue sets   the lines (of 4 characters or more) of the conversation's eligible messages, in order: in
                  WildChat and LMSYS the user's messages of at most 300 characters that are mostly in simplified
                  characters (in LMSYS without a NAME_<n> placeholder), in LCCC the messages at every second
                  position from the located one, spaces removed, under the same limits. The target is cut from the
                  located line; the context is the 40 characters before it of the earlier lines joined by spaces
  chat            own_context is the context cut as above; the context typed after is own_context, or for the
                  kinds unrelated-same and unrelated-cross the context of the case context_from names (a
                  chat case's own_context or a web case's context)
  keys            the toneless full pinyin of the target by pypinyin, ü typed as v
"""
import bisect
import gzip
import hashlib
import json
import os
import re
import sys

import opencc
import pyarrow.parquet as pq
import pypinyin
from pypinyin import Style, lazy_pinyin

PYPINYIN, OPENCC = "0.55.0", "1.4.2"  # the readings and the conversion depend on these packages' tables
SETS = ("web", "long", "word", "lccc", "lmsys", "chat")
SOURCE = {"web": "fineweb2", "long": "fineweb2", "word": "fineweb2", "lccc": "lccc",
          "lmsys": "lmsys", "chat": "wildchat"}
SPLITS = {s: ("dev", "test") for s in SETS}
SPLITS["chat"] = ("dev", "test", "dev.unrelated")
GROUPS = ".groups.tsv"  # chat's group file beside each split
FIELDS = {"web": ["keys", "context", "target"], "lccc": ["keys", "context", "target"],
          "lmsys": ["keys", "context", "target"], "long": ["keys", "context", "target", "source"],
          "word": ["kind", "keys", "context", "target", "source"],
          "chat": ["keys", "context", "target", "kind", "own_context"]}
CONTEXT = 40
RUN = re.compile("[一-鿿]+")
_WIDE = {cp: cp - 0xFEE0 for cp in range(0xFF01, 0xFF5F)}
_WIDE[0x3000] = 0x20
_SPACES = re.compile("[ \t\u00a0\u2000-\u200b\u3000]+")
_t2s = opencc.OpenCC("t2s")


def lines_of(text):
    """The normalized lines of a document or message, empty ones included (a locator's line counts them)."""
    return [_SPACES.sub(" ", line).strip() for line in _t2s.convert(text).translate(_WIDE).split("\n")]


def keys_of(text):
    return "".join(lazy_pinyin(text, style=Style.NORMAL, v_to_u=False)).replace("ü", "v")


def eligible(text, redacted):
    """A message a case may be drawn from or take context from: short enough to be typed, mostly simplified."""
    if len(text) > 300 or sum(a != b for a, b in zip(text, _t2s.convert(text))) > len(text) // 50:
        return False
    return not (redacted and re.search(r"NAME_\d", text))


def dialogue_lines(turns):
    """[(turn, line, text)] of the lines of 4 characters or more of the messages [(turn, text)]."""
    return [(t, j, line) for t, text in turns for j, line in enumerate(lines_of(text)) if len(line) >= 4]


def user_turns(conversation, redacted):
    """The eligible messages [(turn, text)] of a WildChat or LMSYS conversation ([{role, content}])."""
    return [(t, m["content"]) for t, m in enumerate(conversation)
            if m["role"] == "user" and eligible(m["content"], redacted)]


def lccc_turns(conversation, turn):
    """The eligible messages of the person who wrote message turn of an LCCC conversation (a list of strings)."""
    texts = [x.replace(" ", "") for x in conversation]
    return [(t, texts[t]) for t in range(turn % 2, len(texts), 2) if eligible(texts[t], False)]


def cut_dialogue(lines, turn, line, start, length):
    """(context, target) of the case at characters start..start+length of line 'line' of message 'turn'."""
    p = [(t, j) for t, j, _ in lines].index((turn, line))
    para, before = lines[p][2], " ".join(x for _, _, x in lines[:p])
    context = ((before + " ") if before else "") + para[:start]
    return context[-CONTEXT:], para[start:start + length]


def read_table(path):
    rows = [l.rstrip("\n").split("\t") for l in open(path, encoding="utf-8")]
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def read_optional(path):
    """A table that is left out when it has no rows (fixes, texts, the located contexts): its rows, or none."""
    return read_table(path) if os.path.exists(path) else []


def conversation_columns(f):
    """The parquet columns of the messages' role and content alone (the other fields of a message are not read)."""
    paths = [f.schema.column(i).path for i in range(len(f.schema))]
    return [p for p in paths if p.startswith("conversation.") and p.rsplit(".", 1)[1] in ("role", "content")]


def read_rows(path, rows, columns):
    """{row: {column: value}} of the rows with these numbers, reading only the row groups that hold them."""
    f, out, first, rows = pq.ParquetFile(path), {}, 0, sorted(set(rows))
    for g in range(f.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        need = rows[bisect.bisect_left(rows, first):bisect.bisect_left(rows, first + n)]
        if need:
            t = f.read_row_group(g, columns=columns)
            for r in need:
                out[r] = {c: t.column(c)[r - first].as_py() for c in t.column_names}
        first += n
    return out


class Sources:
    """The source datasets, read as the locators ask."""

    def __init__(self, paths):
        self.paths, self.docs, self.lines = paths, {}, {}

    def has(self, name):
        return bool(self.paths.get(name))

    def file(self, name, base):
        p = self.paths[name]
        return p if name == "fineweb2" else os.path.join(p, base)

    def load_web(self, ids):
        """Reads the FineWeb-2 documents with these ids."""
        ids = set(ids) - set(self.docs)
        if not ids:
            return
        path = self.paths["fineweb2"]
        col = pq.read_table(path, columns=["id"]).column("id").to_pylist()
        assert len(set(col)) == len(col), "document ids are not unique"
        row = {d: r for r, d in enumerate(col) if d in ids}
        assert len(row) == len(ids), f"{len(ids) - len(row)} documents are not in \"{path}\""
        got = read_rows(path, row.values(), ["id", "text"])
        self.docs.update({v["id"]: v["text"] for v in got.values()})

    def web_line(self, doc, line):
        if doc not in self.lines:
            self.lines[doc] = lines_of(self.docs[doc])
        return self.lines[doc][line]

    def conversations(self, name, locs):
        """{(file, row, turn): the dialogue lines the row's locator cuts from}"""
        out, by_file = {}, {}
        for l in locs:
            by_file.setdefault(l["file"], []).append(l)
        for base, ls in sorted(by_file.items()):
            path = self.file(name, base)
            if name == "lccc":
                convs = [json.loads(line) for line in gzip.open(path, "rt", encoding="utf-8")]
                for l in ls:
                    out[base, l["row"], l["turn"]] = dialogue_lines(lccc_turns(convs[int(l["row"])], int(l["turn"])))
                continue
            key = "conversation_hash" if name == "wildchat" else "conversation_id"
            f = pq.ParquetFile(path)
            got = read_rows(path, [int(l["row"]) for l in ls], [key] + conversation_columns(f))
            for l in ls:
                v = got[int(l["row"])]
                assert v[key] == l["conversation"], f"\"{base}\" row {l['row']} is another conversation"
                out[base, l["row"], l["turn"]] = dialogue_lines(user_turns(v["conversation"], name == "lmsys"))
        return out


def web_rows(s, locs, src):
    src.load_web(l["doc"] for l in locs)
    rows = []
    for l in locs:
        para, a = src.web_line(l["doc"], int(l["line"])), int(l["start"])
        context = para[:a][-CONTEXT:]
        if s == "web":
            target = para[a:a + int(l["length"])]
            rows.append([keys_of(target), context, target])
        elif s == "long":
            target = "".join(RUN.findall(para[a:int(l["end"])]))
            rows.append([keys_of(target), context, target, l["source"]])
        else:
            sentence = para[a:a + int(l["length"])]
            w = int(l["word_start"])
            rows.append([l["kind"], keys_of(sentence)[int(l["key_start"]):int(l["key_end"])], context + sentence[:w],
                         sentence[w:w + int(l["word_length"])], l["source"]])
    return rows


def dialogue_rows(s, locs, src):
    lines = src.conversations(SOURCE[s], locs)
    rows = []
    for l in locs:
        context, target = cut_dialogue(lines[l["file"], l["row"], l["turn"]], int(l["turn"]), int(l["line"]),
                                       int(l["start"]), int(l["length"]))
        rows.append([keys_of(target), context, target])
    return rows


def apply_fixes(rows, ids, names, fixes, only=None):
    """Replaces, right to left, the spans the fixes name; only: the fields to fix (default all)."""
    pos = {i: k for k, i in enumerate(ids)}
    todo = [f for f in fixes if f["id"] in pos and (only is None or f["field"] in only)]
    for f in sorted(todo, key=lambda f: -int(f["start"])):
        r, c, a = rows[pos[f["id"]]], names.index(f["field"]), int(f["start"])
        r[c] = r[c][:a] + f["text"] + r[c][a + int(f["length"]):]


def apply_texts(rows, ids, names, texts, only=None):
    """Gives the fields the texts name their whole text; only: the fields to set (default all)."""
    pos = {i: k for k, i in enumerate(ids)}
    for t in texts:
        if t["id"] in pos and (only is None or t["field"] in only):
            rows[pos[t["id"]]][names.index(t["field"])] = t["text"]


def rebuild(s, loc_dir, src, fixes=None, cache=None, texts=None):
    """{split: (ids, rows)} of set s: its cases as cut, each a list of the fields FIELDS names.
    fixes, texts: the rows to apply (default: the set's fixes.tsv and texts.tsv); cache: sets already rebuilt,
    {set: result}."""
    if fixes is None:
        fixes = read_optional(f"{loc_dir}/{s}/fixes.tsv")
    if texts is None:
        texts = read_optional(f"{loc_dir}/{s}/texts.tsv")
    out, names = {}, FIELDS[s]
    for sp in SPLITS[s]:
        locs = read_table(f"{loc_dir}/{s}/{sp}.tsv")
        ids = [l["id"] for l in locs]
        assert len(set(ids)) == len(ids), f"{s}/{sp}: an id stands twice"
        rows = web_rows(s, locs, src) if SOURCE[s] == "fineweb2" else dialogue_rows(s, locs, src)
        if s == "chat":  # the group file's fields: the kind, the case's own context, where it is from
            rows = [r + [l["kind"], r[1]] for r, l in zip(rows, locs)]
            apply_fixes(rows, ids, names, fixes, only=["own_context"])
            apply_texts(rows, ids, names, texts, only=["own_context"])
            out[sp] = (ids, rows, locs)
        else:
            apply_fixes(rows, ids, names, fixes)
            apply_texts(rows, ids, names, texts)
            out[sp] = (ids, rows)
    if s == "chat":
        web = cache["web"] if cache and "web" in cache else rebuild("web", loc_dir, src)
        own = {i: r[1] for ids, rows in web.values() for i, r in zip(ids, rows)}
        own.update({i: r[4] for ids, rows, _ in out.values() for i, r in zip(ids, rows)})
        for sp, (ids, rows, locs) in out.items():
            for r, l in zip(rows, locs):
                r[1] = own[l["context_from"]] if l["context_from"] else r[4]
            apply_fixes(rows, ids, names, [f for f in fixes if f["field"] != "own_context"])
            apply_texts(rows, ids, names, [t for t in texts if t["field"] != "own_context"])
            out[sp] = (ids, rows)
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def case_sha256(fields):
    """The SHA-256 of a case: of its fields joined by tabs, chat's group fields after the others."""
    return hashlib.sha256("\t".join(fields).encode()).hexdigest()


def check_sources(loc_dir, src, names):
    """Stops when a source file is not the one the locators were made on."""
    for r in read_table(f"{loc_dir}/sources.tsv"):
        if r["source"] in names:
            p = src.file(r["source"], r["file"])
            if os.path.getsize(p) != int(r["bytes"]) or sha256(p) != r["sha256"]:
                sys.exit(f"\"{p}\" is not the file the locators were made on (sources.tsv)")


def check_versions():
    if pypinyin.__version__ != PYPINYIN or opencc.__version__ != OPENCC:
        sys.exit(f"pypinyin {pypinyin.__version__} and OpenCC {opencc.__version__} found; the files are rebuilt "
                 f"with pypinyin {PYPINYIN} and OpenCC {OPENCC}")


def source_options(ap):
    ap.add_argument("--fineweb2", help="FineWeb-2's cmn_Hani test file, test_00000.parquet")
    ap.add_argument("--wildchat", help="directory with WildChat-1M's train-00000-of-00014.parquet and 00001")
    ap.add_argument("--lccc", help="directory with lccc_base_test.jsonl.gz and lccc_base_valid.jsonl.gz")
    ap.add_argument("--lmsys", help="directory with LMSYS-Chat-1M's six train-*.parquet files")
    ap.add_argument("--sets", default=",".join(SETS))


def needed(s):
    return {"fineweb2", "wildchat"} if s == "chat" else {SOURCE[s]}
