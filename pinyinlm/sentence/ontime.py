"""On-time accuracy: the share of cases whose sentence is right and none of whose keystrokes was answered late.

usage: python ontime.py [--deadlines 100 150 200 300] [--tsv] [--write DIR] NAME=RUN[+RUN...]...

A RUN is either measured or simulated; several joined with "+" are pooled (web + chat):
  OUT_DIR:TIMES.tsv            measured. OUT_DIR is a `rank_eval.py run ... --jobs 1` directory (menus.jsonl: the
                               candidates shown after each case's last key) and TIMES.tsv the driver's
                               DRIVER_KEY_TIMES file of the same run (per key: keys so far, ms from the key to
                               the candidates being ready).
  sim:SENTENCES.tsv:MS:OUT_DIR simulated, for a language model scored offline (decode_eval.py --out
                               SENTENCES.tsv: keys, sentence). OUT_DIR is a measured run of the sentence maker
                               without a step limit on the same cases, with its log (job0.log). A key takes the
                               time Rime took to build the lattice for it plus MS for every model state the
                               sentence maker's search computed at that key (its background steps not counted).
                               This is a lower bound: nothing is charged for the search itself, and the offline
                               scoring expands more states than our search does.

A case counts at deadline T when its first candidate is the target and every key of it but the first was
answered within T ms; the first key is left out because in a run each case starts by taking in a whole new
context at once, which typing never does (as in rank_eval.py latency). With T unbounded this is the plain
sentence accuracy. Also printed: the share of keys over each deadline and the mean / p95 / p99 / max per key.
--write DIR: per NAME and deadline, DIR/NAME@T.txt with one line per case, 1 when it counts, else 0 (for
lm/density.py --extra).
"""

import argparse
import json
import os

import numpy as np


def per_case(rows):
    """Rows (keys so far, value) of a run, grouped by case: a case starts where the keys so far are one key."""
    cases = []
    for keys, value in rows:
        if len(keys) == 1:
            cases.append([])
        cases[-1].append((keys, value))
    return cases


def measured(out_dir, times):
    """Per case: (right, [ms of each key but the first])."""
    menus = [json.loads(l) for l in open(f"{out_dir}/menus.jsonl", encoding="utf-8")]
    rows = [l.rstrip("\n").split("\t") for l in open(times, encoding="utf-8")]
    keyed = per_case((r[0], float(r[1])) for r in rows)
    assert len(keyed) == len(menus), (out_dir, len(keyed), len(menus))
    cases = []
    for m, ks in zip(menus, keyed):
        assert ks[-1][0] == m["keys"], (ks[-1][0], m["keys"])
        cases.append((bool(m["menu"]) and m["menu"][0] == m["target"], [ms for _, ms in ks[1:]]))
    return cases


def simulated(sentences, step_ms, out_dir):
    """Per case: (the offline sentence is right, [lattice ms + search states * step_ms of each key but the first])."""
    menus = [json.loads(l) for l in open(f"{out_dir}/menus.jsonl", encoding="utf-8")]
    said = [l.rstrip("\n").split("\t") for l in open(sentences, encoding="utf-8")]
    assert [s[0] for s in said] == [m["keys"] for m in menus], (sentences, out_dir)
    cost, order = {}, []  # log lines: keys, sentence, ms, states computed, lattice ms, context, background states
    for l in open(f"{out_dir}/job0.log", encoding="utf-8"):
        f = l.rstrip("\n").split("\t")
        if not order or order[-1] != f[0]:
            order.append(f[0])
            cost[len(order) - 1] = 0.0
        cost[len(order) - 1] += float(f[4]) + (int(f[3]) - int(f[6])) * step_ms
    keyed = per_case((k, cost[i]) for i, k in enumerate(order))
    assert len(keyed) == len(menus), (out_dir, len(keyed), len(menus))
    cases = []
    for m, s, ks in zip(menus, said, keyed):
        assert ks[-1][0] == m["keys"], (ks[-1][0], m["keys"])
        cases.append((len(s) > 1 and s[1] == m["target"], [ms for _, ms in ks[1:]]))
    return cases


def load(run):
    if run.startswith("sim:"):
        _, sentences, step_ms, out_dir = run.split(":", 3)
        return simulated(sentences, float(step_ms), out_dir)
    return measured(*run.split(":", 1))


def counts(cases, deadline):
    return np.array([right and max(ms, default=0) <= deadline for right, ms in cases])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("systems", nargs="+")
    p.add_argument("--deadlines", type=float, nargs="+", default=[100, 150, 200, 300])
    p.add_argument("--tsv", action="store_true", help="tab-separated, for a table")
    p.add_argument("--write")
    args = p.parse_args()
    head = ["system", "cases", "accuracy"] + [f"A@{d:g}" for d in args.deadlines] + \
        [f"keys>{d:g}" for d in args.deadlines] + ["mean", "p95", "p99", "max"]
    print(("\t" if args.tsv else "  ").join(head))
    for system in args.systems:
        name, runs = system.split("=", 1)
        cases = [c for run in runs.split("+") for c in load(run)]
        ms = np.array([t for _, k in cases for t in k])
        row = [name, str(len(cases)), f"{100 * np.mean([r for r, _ in cases]):.1f}"]
        row += [f"{100 * counts(cases, d).mean():.1f}" for d in args.deadlines]
        row += [f"{100 * np.mean(ms > d):.2f}%" for d in args.deadlines]
        row += [f"{ms.mean():.1f}", f"{np.percentile(ms, 95):.0f}", f"{np.percentile(ms, 99):.0f}", f"{ms.max():.0f}"]
        print(("\t" if args.tsv else "  ").join(row))
        if args.write:
            os.makedirs(args.write, exist_ok=True)
            for d in args.deadlines:
                with open(os.path.join(args.write, f"{name}@{d:g}.txt"), "w") as f:
                    f.write("".join(f"{int(c)}\n" for c in counts(cases, d)))


if __name__ == "__main__":
    main()
