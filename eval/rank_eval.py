"""Candidate lists of a Rime configuration for word selection cases, and their scores.

usage: python rank_eval.py run USER_DIR CASES.tsv OUT_DIR [--split test] [--yaml FILE] [--jobs 4] [--top 10]
                               [--no-context] [--lua DIR] [--schema rime_ice] [--driver PATH] [--old-librime]
       python rank_eval.py score OUT_DIR... [--sentences EVAL.tsv]

run: types every case's keys into a fresh copy of USER_DIR per job (the sentence maker gets the case's
context through the driver's session property), with FILE as its SCHEMA.custom.yaml and, when DIR is
given, DIR's sentence_maker.lua and charmodel.lua in its lua/; writes OUT_DIR/menus.jsonl (the first
--top candidates of each case) and the sentence maker's per-job logs. A job types its cases one after another in one
engine process, with SENTENCE_MAKER_ISOLATE set, so that the sentence maker starts each as a fresh process would
and no case's result depends on the ones before it (not with --commit, where each case's context is those before). CASES lines are
kind<TAB>keys<TAB>context<TAB>target; a file without the kind column (keys<TAB>context<TAB>target) is read as kind
"sentence".
A file with a header that names the columns keys and entry (the published sets PinyinLM-50K and SkyDict-12K) is read
by its columns: the rows whose split is --split where there is a split, no context where there is no such column, and,
where there is a word (the confusables set), as kind "confusables", whose keys end at the entry's first full-width
comma. With a clause (their one-input.tsv) the keys are those of the clause and the entry.
--no-context types every case without its context.
The driver (default: driver beside this file, built by build_driver.sh) must run on librime NEWEST_LIBRIME or a newer
one, or a run stops before it starts; --old-librime lets an older one through, for a comparison with an older version
on purpose; a schema with a grammar model needs the octagram plugin. OUT_DIR/librime.txt records the
driver, its librime version and its plugins.
score: per kind (and for "word" by number of keys): the share of cases whose target is first, in the
first 2 / 3 / 5, and the mean reciprocal rank (0 beyond --top); for "sentence" cases the first candidate's
accuracy and character error rate, and the same for those without a context where only some have one. A "confusables"
case is right when its word stands at its place in the candidate. A case typed with a clause is judged by the part of
the candidate that stands for the entry: what follows the clause when the candidate has the length of both, else its
last characters. With --sentences (the file of whole sentences the cases came from), the "first" cases
whose sentence is in that file (the line with the case's keys and context) also count whether the first
candidate is the whole target sentence, and the rank of the first candidate that is any shorter prefix of it
(a word the user can pick to go on, though not the first word of the path); the line says how many cases
that is.
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEWEST_LIBRIME = "1.18.0"  # the newest librime release (2026-11-25): a run stops on an older one


def read_table(path, split):
    """The cases of a file with a header, or None for a file without one."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        if not {"keys", "entry"} <= set(rows.fieldnames or ()):
            return None
        rows = [r for r in rows if r.get("split", split) == split]
    if not rows or not all(r["keys"] for r in rows):
        sys.exit(f'no cases with keys in the split "{split}" of "{path}"')
    cases = []
    for r in rows:
        c = {"kind": "sentence", "id": r.get("id", ""), "keys": r["keys"],
             "context": r.get("context", ""), "target": r["entry"]}
        if "word" in r:
            c.update(kind="confusables", word=r["word"], target=r["entry"].split("，")[0])
        if "clause" in r:
            c["clause"] = r["clause"]
        cases.append(c)
    return cases


def read_cases(path, split="test"):
    cases = read_table(path, split)
    if cases is not None:
        return cases
    cases = []
    for line in open(path, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if f[0] in ("word", "first", "sentence"):
            cases.append({"kind": f[0], "keys": f[1], "context": f[2], "target": f[3]})
        else:
            cases.append({"kind": "sentence", "keys": f[0], "context": f[1], "target": f[2]})
    return cases


def parse(out):
    menus, cur = [], None
    for line in out.splitlines():
        if line.startswith("> "):
            cur = []
            menus.append(cur)
        elif line.startswith("  ") and cur is not None:
            idx, _, rest = line[2:].partition(" ")
            cur.append(rest.split("\t")[0])
    return menus


def run_job(i, user_dir, yaml, lua, out_dir, cases, top, env, commit=False, schema="rime_ice", driver=None):
    d = out_dir / f"job{i}"
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(user_dir, d, symlinks=True, ignore=shutil.ignore_patterns("*.userdb", "sync"))
    if yaml:
        shutil.copy(yaml, d / f"{schema}.custom.yaml")
    if lua:  # charmodel_jit.lua where there is one: under LuaJIT it would otherwise come from the current directory
        for f in ("sentence_maker.lua", "charmodel.lua", "charmodel_jit.lua"):
            if f != "charmodel_jit.lua" or (Path(lua) / f).exists():
                shutil.copy(Path(lua) / f, d / "lua" / f)
    log = out_dir / f"job{i}.log"
    if log.exists():
        log.unlink()
    if commit:  # typed and committed one after another: the context is what was committed before
        stdin = "".join(f"{c['keys']}{{space}}\n" for c in cases)
        e = dict(os.environ, SENTENCE_MAKER_LOG=str(log), **env)
    else:
        stdin = "".join(f"{c['keys']}\t{c['context']}\n" for c in cases)
        e = dict(os.environ, **{"SENTENCE_MAKER_CONTEXT_PROPERTY": "1", "SENTENCE_MAKER_ISOLATE": "1",
                                "SENTENCE_MAKER_LOG": str(log), **env})
    # bytes, not text: in text mode Python on Windows writes "\r\n" for every "\n", and the carriage return would
    # reach the engine as one more character of the case's context
    r = subprocess.run([driver, str(d), schema, str(top)], input=stdin.encode("utf-8"), capture_output=True, env=e)
    menus = parse(r.stdout.decode("utf-8"))
    if commit:  # the sentence shown for each case's whole input, from the log (in order)
        lines = [l.rstrip("\n").split("\t") for l in open(log, encoding="utf-8")]
        k, menus = 0, []
        for c in cases:
            last = None
            while k < len(lines):
                inp = lines[k][0]
                if (last is not None and inp != c["keys"]) or not c["keys"].startswith(inp):
                    break
                if inp == c["keys"]:
                    last = lines[k][1]
                k += 1
            menus.append([last] if last else [])
    if len(menus) != len(cases):
        err = r.stderr.decode("utf-8", "replace")[-2000:]
        sys.exit(f"job {i}: {len(menus)} menus for {len(cases)} cases (the driver ended with {r.returncode})\n{err}")
    shutil.rmtree(d)
    return menus


def librime_version(driver):
    """(version, plugins) of the librime the driver runs on."""
    r = subprocess.run([driver, "--version"], capture_output=True, text=True, stdin=subprocess.DEVNULL, check=True)
    f = r.stdout.strip().split("\t")
    return f[0], set(f[1:])


def uses_grammar(user_dir, schema, yaml):
    """Whether the schema, its custom patch in USER_DIR or --yaml sets a grammar model (librime-octagram)."""
    files = [Path(user_dir) / f"{schema}.schema.yaml", Path(user_dir) / f"{schema}.custom.yaml"]
    if yaml:
        files.append(Path(yaml))
    return any(f.exists() and re.search(r"^\s*grammar[/:]", f.read_text(encoding="utf-8"), re.M) for f in files)


def run(args):
    driver = str(Path(args.driver).resolve()) if args.driver else str(HERE / "driver")
    version, plugins = librime_version(driver)
    number = lambda v: [int(x) for x in re.findall(r"\d+", v)]
    if number(version) < number(NEWEST_LIBRIME) and not args.old_librime:
        sys.exit(f"{driver} runs on librime {version}, older than {NEWEST_LIBRIME}: build it with "
                 "build_driver.sh, or pass --old-librime to compare with an older version on purpose")
    # a schema whose grammar model's plugin is missing runs without it and says nothing
    if uses_grammar(args.user_dir, args.schema, args.yaml) and "octagram" not in plugins:
        sys.exit(f"{args.schema} sets a grammar model, but the librime of {driver} has no octagram plugin")
    cases = read_cases(args.cases, args.split)
    if args.no_context:
        cases = [dict(c, context="") for c in cases]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "librime.txt").write_text(f"{driver}\t{version}\t{' '.join(sorted(plugins))}\n")
    n = min(args.jobs, len(cases))
    shards = [cases[len(cases) * i // n:len(cases) * (i + 1) // n] for i in range(n)]
    env = dict(kv.split("=", 1) for kv in args.env)
    with ThreadPoolExecutor(n) as ex:
        results = list(ex.map(lambda i: run_job(i, args.user_dir, args.yaml, args.lua, out, shards[i], args.top, env,
                                                args.commit, args.schema, driver), range(n)))
    with open(out / "menus.jsonl", "w", encoding="utf-8") as f:
        for shard, menus in zip(shards, results):
            for c, m in zip(shard, menus):
                f.write(json.dumps(dict(c, menu=m), ensure_ascii=False) + "\n")


def bucket(c):
    if c["kind"] != "word":
        return c["kind"]
    k = len(c["keys"])
    return "word 1-3 keys" if k <= 3 else "word 4-6 keys" if k <= 6 else "word 7+ keys"


def typed(c, candidate):
    """The part of the candidate that stands for the case's entry: all of it, unless a clause was typed before the entry."""
    if "clause" not in c:
        return candidate
    n = len(c["clause"])
    return candidate[n:] if len(candidate) == n + len(c["target"]) else candidate[-len(c["target"]):]


def right(c, candidate):
    """Whether the candidate is the target, or, for a case with a word, has the word at its place."""
    candidate = typed(c, candidate)
    if "word" not in c:
        return candidate == c["target"]
    at = c["target"].index(c["word"])
    return candidate[at:at + len(c["word"])] == c["word"]


def score(args):
    full = {}
    if args.sentences:
        for line in open(args.sentences, encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            full[(f[0], f[1])] = f[2]
    for d in args.out:
        rows = [json.loads(l) for l in open(Path(d) / "menus.jsonl", encoding="utf-8")]
        groups = {}
        for r in rows:
            groups.setdefault(r["kind"], []).append(r)
            if r["kind"] == "word":
                groups.setdefault(bucket(r), []).append(r)
        bare = [r for r in groups.get("sentence", ()) if not r["context"]]
        if 0 < len(bare) < len(groups["sentence"]):
            groups["sentence, no context"] = bare
        print(d)
        for name in sorted(groups):
            g = groups[name]
            ranks = [next((i for i, c in enumerate(r["menu"], 1) if right(r, c)), None) for r in g]
            def at(k):
                return sum(1 for x in ranks if x and x <= k) / len(g)
            mrr = sum(1 / x for x in ranks if x) / len(g)
            line = (f"  {name:14s} {len(g):5d}  1st {at(1):6.1%}  top2 {at(2):6.1%}  top3 {at(3):6.1%}  "
                    f"top5 {at(5):6.1%}  MRR {mrr:.3f}")
            if name.startswith("sentence"):  # character error rate of the first candidate (edit distance / length)
                def dist(a, b):
                    row = list(range(len(b) + 1))
                    for i, ca in enumerate(a, 1):
                        prev, row[0] = row[0], i
                        for j, cb in enumerate(b, 1):
                            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
                    return row[-1]
                errs = sum(dist(typed(r, r["menu"][0]) if r["menu"] else "", r["target"]) for r in g)
                line += f"  CER {errs / sum(len(r['target']) for r in g):.2%}"
            if name == "first" and full:
                g = [r for r in g if (r["keys"], r["context"]) in full]
                sent = lambda r: full[(r["keys"], r["context"])]
                s = sum(1 for r in g if r["menu"] and r["menu"][0] == sent(r)) / len(g)
                line += f"  sentence {s:6.1%} (of {len(g)} cases with their sentence)"
                # any word that starts the target sentence (a proper prefix of it), not only the first word
                pr = []
                for r in g:
                    t = sent(r)
                    pr.append(next((i + 1 for i, c in enumerate(r["menu"]) if len(c) < len(t) and t.startswith(c)), None))
                line += ("\n  first, any correct prefix word: " + "  ".join(
                    f"top{k} {sum(1 for x in pr if x and x <= k) / len(g):6.1%}" for k in (2, 3, 5))
                    + f"  MRR {sum(1 / x for x in pr if x) / len(g):.3f}")
            print(line)


def main():
    p = argparse.ArgumentParser(description="Types test sets into a headless Rime and scores the candidates; "
                                "the module's docstring says what each command does.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="type the cases of a test set into a headless Rime")
    r.add_argument("user_dir", help="the Rime user directory, copied for each job (setup_user.sh makes one)")
    r.add_argument("cases", help="the test set: a published set's TSV, or lines of keys, context and target")
    r.add_argument("out", help="the directory written: menus.jsonl, the logs and librime.txt")
    r.add_argument("--split", default="test", help="the rows to type of a set with a split column (default: test)")
    r.add_argument("--no-context", action="store_true", help="type every case without its context")
    r.add_argument("--yaml", metavar="FILE", help="a file used as the schema's custom.yaml")
    r.add_argument("--lua", metavar="DIR",
                   help="a directory whose sentence_maker.lua and charmodel.lua replace the user directory's")
    r.add_argument("--jobs", type=int, default=4, help="the engine processes run at once (default: 4)")
    r.add_argument("--top", type=int, default=10, help="the candidates kept for each case (default: 10)")
    r.add_argument("--env", nargs="*", default=[], metavar="NAME=VALUE",
                   help="environment variables for the driver and the plugin (driver.c's header lists the driver's)")
    r.add_argument("--commit", action="store_true", help="commit each case with space, no given contexts")
    r.add_argument("--schema", default="rime_ice", help="the schema to type in (and whose custom.yaml --yaml is)")
    r.add_argument("--driver", help="the driver to run (default: driver beside this file)")
    r.add_argument("--old-librime", action="store_true",
                   help="run on a librime older than 1.18.0, to compare with an older version on purpose")
    s = sub.add_parser("score", help="print the scores of what run wrote")
    s.add_argument("out", nargs="+", help="directories written by run")
    s.add_argument("--sentences", metavar="FILE",
                   help="the file of whole sentences the cases came from: also count the first candidates "
                        "that are the whole sentence")
    args = p.parse_args()
    {"run": run, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
