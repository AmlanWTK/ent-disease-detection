"""leak_dose_slopes.py - Per-seed slopes of the leak dose-response and their spread over seeds.

Reads results/paper/leak_dose/leak_dose.json (written by the dose-response experiment) and, for each copy type, fits
a least-squares line of test accuracy on the leaked share separately for each seed (the no-leak run of that seed plus
its four leak levels), in accuracy points per 10% of test photographs leaked. Reports the per-seed slopes, their mean
and a 95% t-interval over the seeds (df = seeds - 1). The interval describes only these seeds and four levels.

Writes results/paper/leak_dose/slopes.md and slopes.json. No images, no training; runs anywhere.

Usage (repo root):
    python scripts/leak_dose_slopes.py
"""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SRC = os.path.join(REPO, "results", "paper", "leak_dose", "leak_dose.json")
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}   # two-sided 95% t quantiles
NAMES = {"dihedral": "simple copies (mirror / flip / 90 / 180 degrees)",
         "distorted": "distorted copies (+-20 degrees / shear / zoom)"}


def slope(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def main():
    with open(SRC) as f:
        runs = json.load(f)["runs"]
    seeds = sorted({r["seed"] for r in runs})
    out, L = {}, ["# Leak dose-response: per-seed slopes", "",
                  "Least-squares slope of test accuracy on the leaked share, per seed (no-leak run + four leak levels), "
                  "in accuracy points per 10% of test photographs leaked. 95% t-interval over seeds "
                  f"(df = {len(seeds) - 1}); it describes these seeds only.", "",
                  "| Copy type | " + " | ".join(f"Seed {s}" for s in seeds) + " | Mean | 95% t-interval | Rounded: range over seeds; interval |",
                  "|---|" + "---|" * (len(seeds) + 3)]
    for ct in sorted({r["copy_type"] for r in runs} - {"none"}):
        per = []
        for s in seeds:
            pts = [(r["fraction"], r["acc_all"]) for r in runs if r["seed"] == s and r["copy_type"] in (ct, "none")]
            per.append(10 * slope([p[0] for p in pts], [p[1] for p in pts]))   # share 0-1, accuracy 0-1 -> points/10%
        m, sd = statistics.mean(per), statistics.stdev(per)
        h = T975[len(per) - 1] * sd / len(per) ** 0.5
        out[ct] = {"per_seed": dict(zip(map(str, seeds), per)), "mean": m, "ci95": [m - h, m + h]}
        L.append(f"| {NAMES.get(ct, ct)} | " + " | ".join(f"{x:.2f}" for x in per) +
                 f" | {m:.2f} | {m - h:.2f} to {m + h:.2f} | {min(per):.1f}–{max(per):.1f}; {m - h:.1f}–{m + h:.1f} |")
    L += ["", "Source: results/paper/leak_dose/leak_dose.json (scripts/leak_dose_slopes.py)."]
    d = os.path.dirname(SRC)
    with open(os.path.join(d, "slopes.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(d, "slopes.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
