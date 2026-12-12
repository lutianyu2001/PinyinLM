"""Candidate lists of a Rime configuration for word selection cases (lm/build_wordrank.py), and their scores.

usage: python rank_eval.py run USER_DIR CASES.tsv OUT_DIR [--yaml FILE] [--jobs 24] [--top 10] [--lua DIR]
                               [--schema rime_ice] [--driver PATH] [--old-librime]
       python rank_eval.py score OUT_DIR... [--sentences EVAL.tsv]
       python rank_eval.py latency LOG...

run: types every case's keys into a fresh copy of USER_DIR per job (the sentence maker gets the case's
context through the driver's session property), with FILE as its SCHEMA.custom.yaml and, when DIR is
given, DIR's sentence_maker.lua and charmodel.lua in its lua/; writes OUT_DIR/menus.jsonl (the first
--top candidates of each case) and the sentence maker's per-job logs. CASES lines are
kind<TAB>keys<TAB>context<TAB>target[<TAB>...]; an eval3 file (keys<TAB>context<TAB>target) is read as kind
"sentence".
The driver (default: driver beside this file, built by build_driver.sh) must run on librime NEWEST_LIBRIME, the
newest release, or a run stops before it starts; --old-librime lets an older one through, for a comparison with an
older version on purpose; a schema with a grammar model needs the octagram plugin. OUT_DIR/librime.txt records the
driver, its librime version and its plugins.
score: per kind (and for "word" by number of keys): the share of cases whose target is first, in the
first 2 / 3 / 5, and the mean reciprocal rank (0 beyond --top); for "sentence" cases the first candidate's
accuracy and character error rate. With --sentences (the eval3 file the cases came from), "first" cases
also count whether the first candidate is the whole target sentence, and the rank of the first
candidate that is any shorter prefix of it (a word the user can pick to go on, though not the first
word of the path).
latency: the sentence maker's time per keystroke (log field 3, with the ranking filter its time included),
without the first logged keystroke of each case (where the case's new context is computed), for all
keystrokes, those of inputs of at least 5 keys (logged with or without the ranking) and those of 1-3 keys.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEWEST_LIBRIME = "1.18.0"  # the newest librime release (2026-11-25); raise it when a newer one is built here


def read_cases(path):
    cases = []
    for line in open(path, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if f[0] in ("word", "first", "sentence"):
            cases.append({"kind": f[0], "keys": f[1], "context": f[2], "target": f[3], "case": f[4] if len(f) > 4 else ""})
        else:
            cases.append({"kind": "sentence", "keys": f[0], "context": f[1], "target": f[2], "case": ""})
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
        e = dict(os.environ, SENTENCE_MAKER_CONTEXT_PROPERTY="1", SENTENCE_MAKER_LOG=str(log), **env)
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
        sys.exit(f"job {i}: {len(menus)} menus for {len(cases)} cases\n{r.stderr.decode("utf-8", "replace")[-2000:]}")
    shutil.rmtree(d)
    return menus


def librime_version(driver):
    """(version, plugins) of the librime the driver runs on."""
    # in a scratch directory: a driver older than --version takes it for a user directory and creates it
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([driver, "--version"], capture_output=True, text=True, stdin=subprocess.DEVNULL, cwd=tmp)
    if r.returncode != 0 or not r.stdout.strip():
        return "unknown (a driver without --version)", set()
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
    if version != NEWEST_LIBRIME and not args.old_librime:
        sys.exit(f"{driver} runs on librime {version}, not the newest release {NEWEST_LIBRIME}: build it with "
                 "build_driver.sh, or pass --old-librime to compare with an older version on purpose")
    # a schema whose grammar model's plugin is missing runs without it, silently (the 1.18.0 build of 2026-11-28)
    if version != "unknown (a driver without --version)" and uses_grammar(args.user_dir, args.schema, args.yaml) \
            and "octagram" not in plugins:
        sys.exit(f"{args.schema} sets a grammar model, but the librime of {driver} has no octagram plugin")
    cases = read_cases(args.cases)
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


def score(args):
    full = {}
    if args.sentences:
        for i, line in enumerate(open(args.sentences, encoding="utf-8")):
            full[str(i)] = line.rstrip("\n").split("\t")[2]
    for d in args.out:
        rows = [json.loads(l) for l in open(Path(d) / "menus.jsonl", encoding="utf-8")]
        groups = {}
        for r in rows:
            groups.setdefault(r["kind"], []).append(r)
            if r["kind"] == "word":
                groups.setdefault(bucket(r), []).append(r)
        print(d)
        for name in sorted(groups):
            g = groups[name]
            ranks = [r["menu"].index(r["target"]) + 1 if r["target"] in r["menu"] else None for r in g]
            def at(k):
                return sum(1 for x in ranks if x and x <= k) / len(g)
            mrr = sum(1 / x for x in ranks if x) / len(g)
            line = (f"  {name:14s} {len(g):5d}  1st {at(1):6.1%}  top2 {at(2):6.1%}  top3 {at(3):6.1%}  "
                    f"top5 {at(5):6.1%}  MRR {mrr:.3f}")
            if name == "sentence":  # character error rate of the first candidate (edit distance / length)
                def dist(a, b):
                    row = list(range(len(b) + 1))
                    for i, ca in enumerate(a, 1):
                        prev, row[0] = row[0], i
                        for j, cb in enumerate(b, 1):
                            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
                    return row[-1]
                errs = sum(dist(r["menu"][0] if r["menu"] else "", r["target"]) for r in g)
                line += f"  CER {errs / sum(len(r['target']) for r in g):.2%}"
            if name == "first" and full:
                s = sum(1 for r in g if r["menu"] and r["menu"][0] == full.get(r["case"])) / len(g)
                line += f"  sentence {s:6.1%}"
                # any word that starts the target sentence (a proper prefix of it), not only the first word
                pr = []
                for r in g:
                    t = full.get(r["case"], "")
                    pr.append(next((i + 1 for i, c in enumerate(r["menu"]) if len(c) < len(t) and t.startswith(c)), None))
                line += ("\n  first, any correct prefix word: " + "  ".join(
                    f"top{k} {sum(1 for x in pr if x and x <= k) / len(g):6.1%}" for k in (2, 3, 5))
                    + f"  MRR {sum(1 / x for x in pr if x) / len(g):.3f}")
            print(line)


def latency(args):
    import statistics
    for path in args.logs:
        rows, prev = [], None
        for line in open(path, encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            keys = f[0]
            first = prev is None or not (keys.startswith(prev) and len(keys) == len(prev) + 1)
            prev = keys
            if not first:
                rows.append((len(keys), float(f[2]), int(f[3])))
        print(path)
        for name, sel in (("all", lambda k: True), (">=5 keys", lambda k: k >= 5), ("1-3 keys", lambda k: k <= 3)):
            ms = [m for k, m, _ in rows if sel(k)]
            st = [n for k, _, n in rows if sel(k)]
            if len(ms) < 2:
                continue
            q = statistics.quantiles(ms, n=100)
            print(f"  {name:9s} {len(ms):5d} keys  ms mean {statistics.mean(ms):5.1f}  median {statistics.median(ms):5.1f}  "
                  f"p95 {q[94]:5.1f}  p99 {q[98]:5.1f}  max {max(ms):5.1f}  >100 ms {sum(m > 100 for m in ms) / len(ms):.1%}  "
                  f"steps mean {statistics.mean(st):.2f} max {max(st)}  sum {sum(ms) / 1000:.1f} s")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("user_dir")
    r.add_argument("cases")
    r.add_argument("out")
    r.add_argument("--yaml")
    r.add_argument("--lua")
    r.add_argument("--jobs", type=int, default=24)
    r.add_argument("--top", type=int, default=10)
    r.add_argument("--env", nargs="*", default=[])
    r.add_argument("--commit", action="store_true", help="commit each case with space, no given contexts")
    r.add_argument("--schema", default="rime_ice", help="the schema to type in (and whose custom.yaml --yaml is)")
    r.add_argument("--driver", help="the driver to run (default: driver beside this file)")
    r.add_argument("--old-librime", action="store_true", help="run on a librime older than NEWEST_LIBRIME")
    s = sub.add_parser("score")
    s.add_argument("out", nargs="+")
    s.add_argument("--sentences")
    lt = sub.add_parser("latency")
    lt.add_argument("logs", nargs="+")
    args = p.parse_args()
    {"run": run, "score": score, "latency": latency}[args.cmd](args)


if __name__ == "__main__":
    main()
