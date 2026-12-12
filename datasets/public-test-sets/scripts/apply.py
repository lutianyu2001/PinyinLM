"""Applies a test set's patches to its cases as extract.py cuts them, and writes the set's files: <split>.tsv,
<split>.ids.tsv, chat's group files and all.tsv. build.py runs it.

The patches hold the changes without the text of the source datasets. In <PATCHES_DIR>/<set>/:
  rounds.tsv     the rounds in order (round, date, file, reason); each round's file is a changes table
  changes.tsv    change, split, op, id, field, start, length, old, new, from, reason; change numbers the changes
      of the set from 1 (the spans of one edit share it) and reason is one or more codes of
      <PATCHES_DIR>/reasons.tsv, joined by "; "; a line a change:
      delete  the row with this id leaves the split
      insert  a row enters the split at line field (from 1, in the round's result) with this id; the row is cut
              from the source as inserted.tsv says, or, when the case could not be located, is the text in new
              (fields joined by " ¦ ")
      edit    the field of the row with this id changes: characters start..start+length are replaced by new (the
              changes of one field come right to left, each in a row); or, with start empty, the whole field
              becomes new (after a check that it was old, when old is given); or the field takes the context of
              the case that from names
      shape   new '<columns>,chat|plain': the split's columns change
      rename  the row whose id is old takes the id new
  inserted.tsv   the locators of the inserted cases, with the columns of the set's locator tables (extract.py)
  fixes.tsv      id, field, start, length, text, reason: where an inserted case differs from the text cut out
                 (a corrected character), as extract.py's fixes.tsv
  texts.tsv      id, field, text, reason: a field of an inserted case given whole, as extract.py's texts.tsv
  checksums.tsv  id, sha256 of each case of the built set (extract.py's case_sha256), which build.py compares the
                 cases it builds with
<PATCHES_DIR>/chat/contexts.web.tsv (id, doc, line, start) and contexts.chat.tsv (id, file, row, conversation,
turn, line, start) locate the contexts that chat cases are typed after and that are no case's own context:
the 40 characters before start. A case is named by its id; since an inserted case may take the id of the case it
replaces, context_from and from name an inserted case as inserted:<id>. Within a round the deletions come
first, then the renames, the edits and the insertions. fixes.tsv, texts.tsv and the two contexts tables are left
out when they have no rows. The reason of a fix or a text is a code of reasons.tsv: corrected (a character or a key
we corrected), reading (keys that follow a corrected target), keys (keys of a wrong reading), anonymized (a context
whose personal details are replaced by made-up ones) or emptied (a context the set leaves empty).
"""
import os

import extract
from extract import FIELDS, GROUPS, SOURCE, read_optional, read_table

COLUMNS = ["change", "split", "op", "id", "field", "start", "length", "old", "new", "from", "reason"]
JOIN = " ¦ "


def names_of(s, ncol, chat):
    return FIELDS[s][:ncol] + (FIELDS["chat"][3:] if chat else [])


def read_rows(path):
    return [l.rstrip("\n").split("\t") for l in open(path, encoding="utf-8")]


def cut_state(s, cut):
    """{split: [rows, ids, columns, chat]} of the set's cases as extract.rebuild returns them."""
    chat = s == "chat"
    return {sp: [[list(r) for r in rows], list(ids), 3 if chat else len(FIELDS[s]), chat]
            for sp, (ids, rows) in cut.items()}


def changes_of(patches, s):
    return [c for r in read_table(f"{patches}/{s}/rounds.tsv") for c in read_table(f"{patches}/{s}/{r['file']}")]


def cut_inserted(s, patches, src, own=None, fixes=None, texts=None):
    """{id: the fields FIELDS names} of the set's inserted cases, cut from the source, fixed and given their texts.
    own: {id: context} of the cases a context may be taken from (chat); fixes, texts: instead of the
    set's fixes.tsv and texts.tsv."""
    locs = read_table(f"{patches}/{s}/inserted.tsv")
    fixes = read_optional(f"{patches}/{s}/fixes.tsv") if fixes is None else fixes
    texts = read_optional(f"{patches}/{s}/texts.tsv") if texts is None else texts
    ids, names = [l["id"] for l in locs], FIELDS[s]
    assert len(set(ids)) == len(ids), s
    if not locs:
        return {}
    rows = extract.web_rows(s, locs, src) if SOURCE[s] == "fineweb2" else extract.dialogue_rows(s, locs, src)
    if s == "chat":
        rows = [r + [l["kind"], r[1]] for r, l in zip(rows, locs)]
        extract.apply_fixes(rows, ids, names, fixes, only=["own_context"])
        extract.apply_texts(rows, ids, names, texts, only=["own_context"])
        own = dict(own or {})
        own.update({"inserted:" + i: r[4] for i, r in zip(ids, rows)})
        for r, l in zip(rows, locs):
            r[1] = own[l["context_from"]] if l["context_from"] else r[4]
        fixes = [f for f in fixes if f["field"] != "own_context"]
        texts = [t for t in texts if t["field"] != "own_context"]
    extract.apply_fixes(rows, ids, names, fixes)
    extract.apply_texts(rows, ids, names, texts)
    return dict(zip(ids, rows))


def donor_contexts(cut, patches, src):
    """{id: context} of everything a chat case's context may be taken from: the contexts of web's cases, the own
    contexts of chat's cases and of the inserted cases given as text, and the located contexts.
    cut: {set: extract.rebuild's result} of web and chat."""
    own = {i: r[1] for ids, rows in cut["web"].values() for i, r in zip(ids, rows)}
    own.update({"inserted:" + i: r[1] for i, r in cut_inserted("web", patches, src).items()})
    own.update({i: r[4] for ids, rows in cut["chat"].values() for i, r in zip(ids, rows)})
    for s, col in (("web", 1), ("chat", 4)):
        own.update({"inserted:" + c["id"]: c["new"].split(JOIN)[col] for c in changes_of(patches, s)
                    if c["op"] == "insert" and c["new"]})
    web = read_optional(f"{patches}/chat/contexts.web.tsv")
    src.load_web(l["doc"] for l in web)
    own.update({l["id"]: src.web_line(l["doc"], int(l["line"]))[:int(l["start"])][-extract.CONTEXT:] for l in web})
    chat = read_optional(f"{patches}/chat/contexts.chat.tsv")
    lines = src.conversations("wildchat", chat) if chat else {}
    for l in chat:
        at = lines[l["file"], l["row"], l["turn"]]
        own[l["id"]] = extract.cut_dialogue(at, int(l["turn"]), int(l["line"]), int(l["start"]), 0)[0]
    return own


def reshape(r, ncol, n2, width):
    """A row of ncol case columns (then its group columns) as n2 case columns, width columns in all."""
    x = r[:min(ncol, n2)] + [""] * max(0, n2 - ncol) + r[ncol:]
    return x + [""] * (width - len(x))


def apply_round(state, s, changes, cut, own):
    by = {}
    for c in changes:
        by.setdefault(c["split"], []).append(c)
    for sp, ch in by.items():
        rows, ids, ncol, chat = state[sp]
        for c in ch:  # the split's shape first
            if c["op"] == "shape":
                n2, c2 = int(c["new"].split(",")[0]), c["new"].split(",")[1] == "chat"
                rows = [reshape(r, ncol, n2, len(names_of(s, n2, c2))) for r in rows]
                ncol, chat = n2, c2
        names = names_of(s, ncol, chat)
        pos = {i: k for k, i in enumerate(ids)}
        gone = {pos[c["id"]] for c in ch if c["op"] == "delete"}  # by the ids the rows had before this round
        for c in ch:
            if c["op"] == "rename":
                assert pos[c["old"]] not in gone
                ids[pos[c["old"]]] = c["new"]
        pos = {ids[k]: k for k in range(len(ids)) if k not in gone}
        for c in ch:
            if c["op"] == "edit":
                r, col = rows[pos[c["id"]]], names.index(c["field"])
                if c["from"]:
                    r[col] = own[c["from"]]
                elif c["start"]:
                    a, n = int(c["start"]), int(c["length"])
                    assert a + n <= len(r[col]), c
                    r[col] = r[col][:a] + c["new"] + r[col][a + n:]
                else:
                    assert not c["old"] or r[col] == c["old"], c
                    r[col] = c["new"]
        keep = [k for k in range(len(rows)) if k not in gone]
        rows, ids = [rows[k] for k in keep], [ids[k] for k in keep]
        for c in sorted((c for c in ch if c["op"] == "insert"), key=lambda c: (int(c["field"]), c["id"])):
            r = c["new"].split(JOIN) if c["new"] else cut[c["id"]][:ncol] + (cut[c["id"]][3:] if chat else [])
            assert len(r) == len(names), c
            rows.insert(int(c["field"]) - 1, r)
            ids.insert(int(c["field"]) - 1, c["id"])
        state[sp] = [rows, ids, ncol, chat]


def write(state, s, d):
    """Writes the set's files."""
    os.makedirs(d, exist_ok=True)
    out = {}
    for sp, (rows, ids, ncol, chat) in state.items():
        out[f"{sp}.tsv"] = "".join("\t".join(r[:ncol]) + "\n" for r in rows)
        out[f"{sp}.ids.tsv"] = "".join(i + "\n" for i in ids)
        if chat:
            out[f"{sp}{GROUPS}"] = "".join("\t".join(r[ncol:]) + "\n" for r in rows)
    if s not in ("long", "word"):
        out["all.tsv"] = out["dev.tsv"] + out["test.tsv"]
    for name, text in out.items():
        with open(f"{d}/{name}", "w", encoding="utf-8") as f:
            f.write(text)


def build(s, patches, cut, src, own=None):
    """The set's state after its rounds: {split: [rows, ids, columns, chat]}. cut: {set: extract.rebuild's
    result}, with web's beside chat's."""
    if s == "chat" and own is None:
        own = donor_contexts(cut, patches, src)
    state = cut_state(s, cut[s])
    inserted = cut_inserted(s, patches, src, own)
    for r in read_table(f"{patches}/{s}/rounds.tsv"):
        apply_round(state, s, read_table(f"{patches}/{s}/{r['file']}"), inserted, own)
    return state
