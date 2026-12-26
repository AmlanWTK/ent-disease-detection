"""
number_check.py - Trace the manuscript's numbers to their source, in two levels.

Level A (Related work 2.1, Methods, Results): each section is checked only against its own source files (SOURCES
below). A number is traced when a value in those files rounds to it at the precision it is written with (or x100 when
it is written with %; signs ignored).
Level B (Abstract, Introduction, Discussion, Conclusion, Highlights): each number must match, at its written precision,
a number written in the Level A sections, the tables or the supplement - so the summary cannot drift from the results.

Because a large file holds many values, a wrong number can match one by chance. For each section the report gives that
chance (the share of random numbers of the same form that would pass), so a "traced" mark is only as strong as it says.
Untraced numbers are listed with their context for a person to check: they may be derived (a difference), settings
(epochs, image size) or plain errors.

Usage:  python scripts/number_check.py submission/manuscript_export.md [--supplement submission/supplement_export.md]
                                       [--out results/paper/number_check.md]
"""

import argparse
import bisect
import glob
import os
import random
import re

SKIP = ("Draft status", "References", "Figures and supplementary material", "Submission materials",
        "Cover letter (draft)", "Suggested reviewers (draft)", "Declarations")
SUMMARY = ("Abstract", "1 Introduction", "5", "6 Conclusion", "Highlights", "Leakage inflates")
P = "results/paper/"
ALL_PAPER = [P + "leak/*", P + "detector/*.md", P + "detector/*.json", P + "external/**/*.md",
             P + "external/**/*.json", P + "zenodo_leak/*", P + "zenodo_leak_paired/*", P + "sweep/*", P + "stats/*.md", P + "stats/*.json",
             P + "cv_benchmark/*", P + "cv_benchmark_v1c/*", P + "leak_v1c_6cls/**/*.txt", P + "nn_test/*", "release/README.md", "release/MANIFEST.json",
             P + "rashid_repro/*.md", P + "rashid_repro/*.json", P + "rashid_repro/*.txt",
             P + "software_versions.md"]
NEW = [P + "leak_v1c/**/*.json", P + "leak_v1c/**/*.md", P + "sweep_v1c/*", P + "split_v1c/*", P + "v9c/*.md",
       P + "v9c/*.json", P + "v9c/*.txt", P + "leak_dose/*", P + "kaggle_oral/**/*.md", P + "kaggle_oral/**/*.json",
       P + "copy_benchmark/*.md", P + "copy_benchmark/*.json", P + "rashid_repro_v1c/*", P + "nn_test_v1c/*",
       P + "detector/*.md", P + "detector/*.json"]
MODELS = ["results/models/mouth_mod_*/**/*.md", "results/models/mouth_mod_*/**/*.json",
          "results/models/mouth_mod_*/**/*.txt", "results/model_results.md", "docs/MODEL_LOG.md"]
SOURCES = {  # section-number prefix -> globs (sections of the 2026-12 manuscript)
    "2": ["docs/mod_literature.md", P + "literature/search_log.md"],
    "3": ALL_PAPER + NEW + MODELS,
    "4.1": [P + "leak/*", "release/README.md", "release/MANIFEST.json", P + "detector/*.md", P + "detector/*.json",
            P + "copy_benchmark/*.md", P + "copy_benchmark/*.json", P + "split_v1c/*"],
    "4.2": [P + "leak/*", P + "leak_v1c/**/*.json", P + "leak_v1c/**/*.md", P + "nn_test/*", P + "nn_test_v1c/*",
            P + "stats/*.md", P + "stats/*.json", P + "sweep/*", P + "sweep_v1c/*"],
    "4.3": [P + "sweep/*", P + "sweep_v1c/*", P + "rashid_repro/*.md", P + "rashid_repro/*.json",
            P + "rashid_repro_v1c/*"],
    "4.4": MODELS + [P + "stats/*.md", P + "stats/*.json", P + "cv_benchmark/*", P + "v9c/*.md", P + "v9c/*.json",
                     P + "v9c/*.txt", P + "split_v1c/*", P + "detector/sensitivity.md", P + "detector/residual_copies.md"],
    "4.5": [P + "stats/*.md", P + "stats/*.json", P + "cv_benchmark/*", P + "sweep_v1c/*", P + "v9c/*.md",
            P + "v9c/*.json"],
    "4.6": [P + "stats/*.md", P + "stats/*.json", P + "v9c/*.md", P + "v9c/*.json"] + MODELS,
    "4.7": [P + "external/**/*.md", P + "external/**/*.json", P + "stats/paired_*"],
    "4.8": [P + "zenodo_leak/*", P + "zenodo_leak_paired/*", P + "smart_om/*"],
    "4.9": [P + "leak_dose/*"],
    "4.10": [P + "kaggle_oral/**/*.md", P + "kaggle_oral/**/*.json"],
}
NUM = re.compile(r"(?<![\w.])[−\-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[−\-+]?\d+(?:\.\d+)?")


def parse(s):
    s = s.replace("−", "-").replace(",", "").lstrip("+")
    return abs(float(s)), (len(s.split(".")[1]) if "." in s else 0)


def values_in(text):
    out = []
    for m in NUM.finditer(text):
        try:
            out.append(parse(m.group(0))[0])
        except ValueError:
            pass
    return out


_cache = {}


def file_values(globs, root):
    key = tuple(globs)
    if key not in _cache:
        vals = set()
        for g in globs:
            for p in glob.glob(os.path.join(root, g), recursive=True):
                if os.path.isfile(p) and os.path.getsize(p) < 5_000_000:
                    vals.update(values_in(open(p, encoding="utf-8", errors="ignore").read()))
        _cache[key] = sorted(vals)
    return _cache[key]


def traced(x, dec, vals, pct):
    half = 0.5 * 10 ** (-dec) + 1e-9
    for k in ((1, 100) if pct else (1,)):
        i = bisect.bisect_left(vals, (x - half) / k)
        if i < len(vals) and vals[i] <= (x + half) / k:
            return True
    return False


def chance(vals, rng):
    """share of random 'xx.x%' accuracies that would pass against these values"""
    return sum(traced(round(rng.uniform(50, 100), 1), 1, vals, True) for _ in range(1000)) / 1000


def numbers(md_lines):
    section, out = "", []
    for ln, line in enumerate(md_lines, 1):
        h = re.match(r"^#{1,3} (.*)", line)
        if h:
            section = h.group(1).strip()
            continue
        if any(section.startswith(s) for s in SKIP):
            continue
        clean = re.sub(r"\\\[[\d,–\- ]+\\\]|\[[\d,–\- ]+\]", " ", line)
        clean = re.sub(r"doi:\S+|https?://\S+|`[^`]*`|\b[vV]\d+\b|S\d+[a-d]?\b|Table \d|Figure \d|Section \d(\.\d)?", " ", clean)
        for m in NUM.finditer(clean):
            x, dec = parse(m.group(0))
            if dec == 0 and (x <= 20 or 1990 <= x <= 2030):
                continue
            pct = clean[m.end():m.end() + 2].lstrip().startswith("%")
            ctx = clean[max(0, m.start() - 70):m.end() + 45].strip().replace("|", "/")
            out.append((section, ln, m.group(0), x, dec, pct, ctx))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("markdown")
    ap.add_argument("--supplement", default=os.path.join("submission", "supplement_export.md"))
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default=os.path.join("results", "paper", "number_check.md"))
    args = ap.parse_args()
    rng = random.Random(0)

    nums = numbers(open(args.markdown, encoding="utf-8").read().splitlines())
    is_summary = lambda s: any(s == k or s.startswith(k + " ") or (k == "5" and s.startswith("5.")) for k in SUMMARY)
    pool_vals = sorted({x for s, *_r in nums if not is_summary(s) for x in [_r[2]]}
                       | (set(values_in(open(args.supplement, encoding="utf-8").read()))
                          if os.path.exists(args.supplement) else set()))

    stats, rows = {}, []
    for s, ln, raw, x, dec, pct, ctx in nums:
        if is_summary(s):
            level, vals = "B", pool_vals
        else:
            key = next((k for k in sorted(SOURCES, key=len, reverse=True) if s.startswith(k)), None)
            if key is None:
                continue
            level, vals = "A", file_values(SOURCES[key], args.root)
        st = stats.setdefault(s, {"level": level, "n": 0, "bad": 0, "chance": chance(vals, rng)})
        st["n"] += 1
        if not traced(x, dec, vals, pct):
            st["bad"] += 1
            rows.append((s, ln, raw, ctx))

    n = sum(v["n"] for v in stats.values())
    L = ["# Number check", "", f"Manuscript `{args.markdown}`; {n} numbers checked, {len(rows)} untraced.", "",
         "Level A: checked against the section's own result files. Level B: checked against the numbers written in the "
         "Results, Methods, tables and supplement. *Chance* = share of random 'xx.x%' accuracies that would pass "
         "against the same values (lower is a stronger check).", "",
         "| Section | Level | Numbers | Untraced | Chance |", "|---|---|---|---|---|"]
    L += [f"| {s} | {v['level']} | {v['n']} | {v['bad']} | {v['chance']:.0%} |" for s, v in stats.items()]
    L += ["", "## Untraced numbers", "", "| Section | Line | Number | Context |", "|---|---|---|---|"]
    L += [f"| {s} | {ln} | {r} | {c} |" for s, ln, r, c in rows]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"[numbers] {n} checked, {len(rows)} untraced -> {args.out}")


if __name__ == "__main__":
    main()
