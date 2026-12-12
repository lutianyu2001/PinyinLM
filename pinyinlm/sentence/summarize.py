"""usage: python summarize.py CASES.tsv LOG — accuracy of the sentence for each full input, and the cost per key."""
import statistics
import sys

cases = {l.split("\t")[0]: l.rstrip("\n").split("\t")[2] for l in open(sys.argv[1], encoding="utf-8")}
final, ms, steps, lat = {}, [], [], []
for line in open(sys.argv[2], encoding="utf-8"):
    keys, text, t, n, tl = line.rstrip("\n").split("\t")[:5]
    ms.append(float(t)); steps.append(int(n)); lat.append(float(tl))
    if keys in cases:
        final[keys] = text
right = sum(final.get(k) == v for k, v in cases.items())
q = statistics.quantiles(ms, n=20)
print(f"{len(cases)} cases, right {right} ({right / len(cases):.1%}); {len(ms)} keystrokes: "
      f"ms mean {statistics.mean(ms):.1f}, median {statistics.median(ms):.1f}, p95 {q[18]:.1f}, max {max(ms):.1f}; "
      f"model steps per key mean {statistics.mean(steps):.1f}, max {max(steps)}; lattice ms mean {statistics.mean(lat):.1f}")
