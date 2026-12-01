"""
archive_results.py - Copy every model's result files into results/ (small text files, kept in git),
so the numbers of every experiment survive even if models/ is deleted or lives on another PC.

For each models/<version>/metrics.json it copies the text results of that version
(test_report.txt, metrics.json, cancer_boost_report.txt / .json, alarm.json, history.csv,
fold*/history.csv, YOLO train/results.csv and args.yaml), never weights or images.
It also copies the dataset summaries (split, external import, bleeding datasets) and
docs/model_results.md, and writes results/INDEX.md: one table of all versions with date,
git commit and headline numbers.

Usage (repo root):
    python scripts\\archive_results.py
Then commit results/ (run_mouth.bat prints the git commands at the end).
"""

import argparse
import glob
import json
import os
import shutil
import time

RESULT_FILES = ["metrics.json", "test_report.txt", "cancer_boost_report.txt", "cancer_boost.json", "alarm.json",
                "history.csv", "fold*/history.csv", "rep*_fold*/history.csv", "train/results.csv", "train/args.yaml"]
DATA_SUMMARIES = ["data/mouth/mod/split_v1/split_summary.txt", "data/mouth/mod/split_v2/import_summary.txt",
                  "data/bleeding/*/summary.txt", "reports/mouth_mod/*.txt"]
MAX_BYTES = 2_000_000


def pct(x):
    return "-" if x is None else f"{x * 100:.1f}%"


def copy(src, dst):
    if os.path.getsize(src) > MAX_BYTES:
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return True


def headline(m):
    if "box" in m:   # bleeding detector
        ps = m.get("frame_per_source") or {}
        wce = ps.get("wce") or m.get("frame", {})
        mouth = ps.get("all non-wce") or next((v for k, v in ps.items() if k not in ("wce", "all")), None)
        s = (f"WCE: {pct(wce.get('sensitivity'))} bleeding caught, {pct(wce.get('specificity'))} clean OK; "
             f"mAP@0.5 {m['box']['mAP50']:.3f}; alarm conf {m.get('alarm_conf')}")
        if mouth:
            s += (f"; mouth: {mouth['tp']}/{mouth['tp'] + mouth['fn']} bleeding caught, "
                  f"{pct(mouth['specificity'])} clean OK")
        return s
    s = f"test acc {pct(m.get('test_accuracy'))}, macro F1 {m.get('test_macro_f1', '-')}"
    if m.get("cv_macro_f1") is not None:
        s += f", CV macro F1 {m['cv_macro_f1']}"
    b = m.get("cancer_boost")
    if b:
        t = b["test_after"]
        s += f"; with cancer boost x{b['weight']}: acc {pct(t['accuracy'])}, macro F1 {t['macro_f1']}, " \
             f"cancer {t['cancer_caught']}/{t['cancer_total']}"
    return s


def main():
    ap = argparse.ArgumentParser(description="Archive result files of all models into results/")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    rows, n_files = [], 0
    for mp in sorted(glob.glob(os.path.join(args.models, "*", "metrics.json"))):
        mdir = os.path.dirname(mp)
        version = os.path.basename(mdir)
        for pattern in RESULT_FILES:
            for src in glob.glob(os.path.join(mdir, pattern)):
                rel = os.path.relpath(src, mdir)
                n_files += copy(src, os.path.join(args.out, "models", version, rel))
        with open(mp) as f:
            m = json.load(f)
        rows.append((m.get("trained_at", "?"), version, "bleeding" if "box" in m else "disease",
                     m.get("git_commit", ""), headline(m), (m.get("note") or "").replace("|", "/")))
    for pattern in DATA_SUMMARIES:
        for src in glob.glob(pattern):
            n_files += copy(src, os.path.join(args.out, "data", os.path.relpath(src, "data" if src.startswith("data") else ".")))
    if os.path.exists(os.path.join("docs", "model_results.md")):
        n_files += copy(os.path.join("docs", "model_results.md"), os.path.join(args.out, "model_results.md"))
    live = {}
    for name in ("live_disease.txt", "live_bleeding.txt"):
        p = os.path.join(args.models, name)
        if os.path.exists(p):
            live[name] = open(p).read().strip()

    lines = ["# Archived results (auto-generated)", "",
             f"Written by `python scripts/archive_results.py` on {time.strftime('%Y-%m-%d %H:%M')}. Do not edit by hand.",
             "Raw files per version: `results/models/<version>/` (test_report.txt, metrics.json, ...).",
             "Why each version was made and what changed: [docs/VERSION_CHANGES.md](../docs/VERSION_CHANGES.md) and "
             "[docs/MODEL_LOG.md](../docs/MODEL_LOG.md).", ""]
    if live:
        lines += ["Live demo uses: " + ", ".join(f"`{v}`" for v in live.values()), ""]
    lines += ["| Trained | Version | Task | Git commit | Headline numbers | Note |", "|---|---|---|---|---|---|"]
    lines += [f"| {d} | {v} | {t} | {c} | {h} | {n} |" for d, v, t, c, h, n in sorted(rows)]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"archived {n_files} files of {len(rows)} models into {args.out}{os.sep}  (index: {os.path.join(args.out, 'INDEX.md')})")


if __name__ == "__main__":
    main()
