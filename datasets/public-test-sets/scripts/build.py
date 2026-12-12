"""Builds the six test sets from the public source datasets: cuts every case out of its source as the locator tables
say (extract.py), applies the patches (apply.py), writes each set's files and compares the SHA-256 of every case with
the patches' checksums.tsv.

usage: python build.py <LOCATORS_DIR> <PATCHES_DIR> <OUT_DIR> [--fineweb2 <test_00000.parquet>] [--wildchat <DIR>]
           [--lccc <DIR>] [--lmsys <DIR>] [--sets web,chat,...] [--no-checksum]
  writes <OUT_DIR>/<set>/. When cases do not match their SHA-256, the sets are kept all the same, an error says so and
  <OUT_DIR>/mismatches.tsv lists the cases (id, expected_sha256, actual_sha256; the expected one is empty for a case
  that should not be there, the actual one for a case that is missing). A set whose source is not given is skipped;
  chat needs FineWeb-2 too, for the contexts it takes from web.
"""
import argparse
import os
import sys

import apply
import extract

SHOWN = 10  # up to this many mismatched cases are named in the error


def report(bad, path):
    """Writes the mismatched cases [(id, expected, actual)] to the table at path and says so on stderr."""
    with open(path, "w", encoding="utf-8") as f:
        f.writelines("\t".join(r) + "\n" for r in [("id", "expected_sha256", "actual_sha256")] + bad)
    ids = ": " + ", ".join(r[0] for r in bad) if len(bad) <= SHOWN else ""
    print(f"ERROR: SHA-256 mismatch in {len(bad):,} case{'s' * (len(bad) > 1)}{ids}\n"
          f"The built sets are kept. The expected and actual SHA-256 of each case are in \"{path}\".", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("locators")
    ap.add_argument("patches")
    ap.add_argument("out")
    extract.source_options(ap)
    ap.add_argument("--no-checksum", action="store_true", help="do not compare the source files with sources.tsv")
    o = ap.parse_args()
    extract.check_versions()
    src = extract.Sources({k: getattr(o, k) for k in ("fineweb2", "wildchat", "lccc", "lmsys")})
    sets = [s for s in extract.SETS if s in o.sets.split(",")]
    names = {"fineweb2": "FineWeb-2", "wildchat": "WildChat-1M", "lccc": "LCCC", "lmsys": "LMSYS-Chat-1M"}
    for s in sets:
        missing = sorted(n for n in extract.needed(s) if not src.has(n))
        if missing:
            print(f"{s}: skipped, {' and '.join(names[n] for n in missing)} is not downloaded"
                  + (" (set `HF_TOKEN`)" if "lmsys" in missing else ""))
    sets = [s for s in sets if all(src.has(n) for n in extract.needed(s))]
    if not o.no_checksum:
        extract.check_sources(o.locators, src, set().union(*[extract.needed(s) for s in sets]) if sets else set())
    table = f"{o.out}/mismatches.tsv"
    if os.path.exists(table):  # an earlier run's
        os.remove(table)
    cut, bad = {}, []
    for s in sets:
        if s == "chat" and "web" not in cut:
            cut["web"] = extract.rebuild("web", o.locators, src)
        cut[s] = extract.rebuild(s, o.locators, src, cache=cut)
        state = apply.build(s, o.patches, cut, src)
        apply.write(state, s, f"{o.out}/{s}")
        want = {r["id"]: r["sha256"] for r in extract.read_table(f"{o.patches}/{s}/checksums.tsv")}
        got = {i: extract.case_sha256(r) for rows, ids, _, _ in state.values() for i, r in zip(ids, rows)}
        bad += [(i, want.get(i, ""), got.get(i, "")) for i in sorted(set(want) | set(got)) if want.get(i) != got.get(i)]
        print(f"{s}: {len(got):,} cases built", flush=True)
    if bad:
        report(bad, table)


if __name__ == "__main__":
    main()
