"""
model_results.py - Collect metrics.json of every trained model into one table
(docs/model_results.md), and optionally pick the best models for the live demo.

Usage (repo root):
    python scripts\\model_results.py            # writes docs\\model_results.md
    python scripts\\model_results.py --pick     # + models\\live_disease.txt / models\\live_bleeding.txt

--pick chooses the disease model with the highest TEST macro-F1 *as the live demo runs it*
(if the model has a cancer_boost.json, the live demo applies it, so its boosted score is used) and the bleeding
detector that beat the version it was compared with on mouth test frames ((caught + clean OK) / 2; mouth first,
since the device looks into mouths), else the one with the best alarm on the WCE test frames. run_mouth.bat uses those two files for
the live demo. Note: with only ~74 test images, differences of a few points can
be luck; look at the 95% intervals in the table.

The WHY behind each model (what changed and for what reason) is written by hand
in docs/MODEL_LOG.md. This script only fills in the numbers.
"""

import argparse
import glob
import json
import os
import sys
import time


def load(models_dir):
    out = []
    for p in sorted(glob.glob(os.path.join(models_dir, "*", "metrics.json"))):
        with open(p) as f:
            m = json.load(f)
        d = os.path.dirname(p)
        m.setdefault("version", os.path.basename(d))
        m.setdefault("trained_at", time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p))))
        m["_dir"] = d
        if "kind" not in m:
            m["kind"] = "bleeding_detector" if "box" in m else "disease_classifier"
        out.append(m)
    return out


def live_f1(m):
    """Test macro F1 of the model as the live demo runs it (with its cancer boost, if any)."""
    b = m.get("cancer_boost")
    return b["test_after"]["macro_f1"] if b else m["test_macro_f1"]


def pct(x):
    return "-" if x is None else f"{x * 100:.1f}%"


def ci(c):
    return "" if not c else f" ({c[0] * 100:.0f}-{c[1] * 100:.0f})"


def disease_rows(ms):
    rows = ["| Version | Trained | Network | Models | Tricks | Classes | Test accuracy (95% CI) | "
            "Test macro F1 (95% CI) | CV macro F1 | Note |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for m in sorted(ms, key=lambda m: m["trained_at"]):
        tricks = [t for t, on in (("endoscope-aug", m.get("endoscope_aug")),
                                  (f"two-stage {m.get('freeze_epochs')}", m.get("freeze_epochs")),
                                  (f"mix {m.get('mix')}", m.get("mix")), ("flip-TTA", m.get("tta")),
                                  (f"+{m.get('n_extra')} external photos", m.get("n_extra"))) if on]
        rows.append(f"| {m['version']} | {m['trained_at']} | {m.get('arch', '?')} @ {m.get('img', 224)}px | "
                    f"{m.get('n_members', m.get('folds', 1))} | {', '.join(tricks) or '-'} | {len(m.get('classes', []))} | "
                    f"{pct(m.get('test_accuracy'))}{ci(m.get('test_accuracy_ci95'))} | "
                    f"{pct(m.get('test_macro_f1'))}{ci(m.get('test_macro_f1_ci95'))} | "
                    f"{pct(m.get('cv_macro_f1'))} | {m.get('note', '')} |")
    return rows


def short_path(p):
    """models\\bleeding_v1\\best.pt -> bleeding_v1/best.pt"""
    return "/".join(str(p).replace("\\", "/").split("/")[-2:])


def wce_frame(m):
    """Frame metrics on the WCEBleedGen test frames (the same 369 frames for every version)."""
    return (m.get("frame_per_source") or {}).get("wce") or m.get("frame", {})


def bleed_score(m):
    """Pick rule (mouth first, since 2026-12-01): a detector that beat the version it was compared with on the mouth
    test frames wins; if several did, the latest-trained (each builds on the previous one); otherwise the best
    balanced accuracy (caught + clean OK) / 2 on the WCE frames."""
    fr = wce_frame(m)
    won = False
    if m.get("frame_per_source") and (m.get("compare") or {}).get("per_source"):   # re-judged with the current rule
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "bleeding"))
        from train_detector import judge_vs_compare
        won = bool(judge_vs_compare(m["frame_per_source"], m["compare"]["per_source"]))
    return (won, m.get("trained_at", "") if won else "", (fr.get("sensitivity", 0) + fr.get("specificity", 0)) / 2)


def mouth_cell(m):
    ps = m.get("frame_per_source") or {}
    key = "all non-wce" if "all non-wce" in ps else next((k for k in ps if k not in ("wce", "all")), None)
    if not key:
        return "-"
    fr = ps[key]
    return f"{pct(fr['sensitivity'])} / {pct(fr['specificity'])} ({fr['frames']} frames)"


def bleeding_rows(ms):
    rows = ["| Version | Trained | Start weights | Epochs | mAP@0.5 | Alarm conf | Bleeding frames caught (WCE) | "
            "Clean frames OK (WCE) | Mouth frames: caught / clean OK | Note |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in sorted(ms, key=lambda m: m["trained_at"]):
        fr = wce_frame(m)
        rows.append(f"| {m['version']} | {m['trained_at']} | {short_path(m.get('start_weights', '?'))} | "
                    f"{m.get('epochs', '?')} | {m['box']['mAP50']:.3f} | {m.get('alarm_conf', m.get('conf', '?'))} | "
                    f"{pct(fr.get('sensitivity'))} ({fr.get('tp', '?')}/{fr.get('tp', 0) + fr.get('fn', 0)}) | "
                    f"{pct(fr.get('specificity'))} ({fr.get('tn', '?')}/{fr.get('tn', 0) + fr.get('fp', 0)}) | "
                    f"{mouth_cell(m)} | {m.get('note', '')} |")
    return rows


def main():
    ap = argparse.ArgumentParser(description="Collect model metrics into docs/model_results.md")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default=os.path.join("docs", "model_results.md"))
    ap.add_argument("--pick", action="store_true", help="Write models/live_disease.txt and live_bleeding.txt")
    args = ap.parse_args()

    ms = load(args.models)
    dis = [m for m in ms if m["kind"] == "disease_classifier" and m.get("test_macro_f1") is not None]
    ble = [m for m in ms if m["kind"] == "bleeding_detector"]
    best_d = max(dis, key=live_f1) if dis else None
    best_b = max(ble, key=bleed_score) if ble else None

    lines = ["# Model results (auto-generated)", "",
             "Made by `python scripts/model_results.py` from each `models/*/metrics.json`. Do not edit by hand.",
             "Why each model was trained and what we learned: see [MODEL_LOG.md](MODEL_LOG.md).", "",
             f"Last updated: {time.strftime('%Y-%m-%d %H:%M')}", "",
             "## Best models (used by the live demo)", "",
             f"- Disease: **{best_d['version'] if best_d else '-'}**"
             + (f" (test macro F1 {pct(live_f1(best_d))}"
                + (f" with cancer boost x{best_d['cancer_boost']['weight']}" if best_d.get("cancer_boost") else "") + ")"
                if best_d else ""),
             f"- Bleeding: **{best_b['version'] if best_b else '-'}**"
             + (f" (WCE test: {pct(wce_frame(best_b).get('sensitivity'))} of bleeding frames caught, "
                f"{pct(wce_frame(best_b).get('specificity'))} of clean frames OK; alarm conf "
                f"{best_b.get('alarm_conf', best_b.get('conf'))})"
                if best_b else ""), "",
             "## Disease classifiers", "",
             "Same 74 test images for every version (leakage-free split v1). CV = cross-validation over the"
             " train+val images (only for ensembles; more reliable than 74 test images).", ""]
    lines += disease_rows(dis) + ["", "## Bleeding detectors", "",
                                  "WCE columns: the same 369 WCEBleedGen test frames for every version. Mouth column: test frames from"
                                  " added mouth sources (e.g. Roboflow BleedingGum), only for detectors trained with them.", ""]
    lines += bleeding_rows(ble) + [""]
    boosted = [m for m in dis if m.get("cancer_boost")]
    if boosted:
        lines += ["## Cancer boost (tune_cancer.py)", "",
                  "Cancer probability x weight, so fewer cancers are missed. Weight chosen without the test images;"
                  " test numbers before -> after.", "",
                  "| Version | Weight | Chosen on | Test cancer recall | Cancer precision | Non-cancer called cancer | Test macro F1 |",
                  "|---|---|---|---|---|---|---|"]
        for m in boosted:
            b, t0, t1 = m["cancer_boost"], m["cancer_boost"]["test_before"], m["cancer_boost"]["test_after"]
            lines.append(f"| {m['version']} | {b['weight']} | {b['tuned_on']} | {pct(t0['cancer_recall'])} -> "
                         f"**{pct(t1['cancer_recall'])}** ({t1['cancer_caught']}/{t1['cancer_total']}) | "
                         f"{pct(t0['cancer_precision'])} -> {pct(t1['cancer_precision'])} | "
                         f"{t0['false_cancer']} -> {t1['false_cancer']} | {pct(t0['macro_f1'])} -> {pct(t1['macro_f1'])} |")
        lines.append("")
    for m in dis:
        if m.get("ablation"):
            lines += [f"### What each part adds: {m['version']}", "", "| Variant | Accuracy | Macro F1 |", "|---|---|---|"]
            lines += [f"| {a['variant']} | {pct(a['accuracy'])} | {pct(a['macro_f1'])} |" for a in m["ablation"]]
            lines.append("")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {args.out}  ({len(dis)} disease models, {len(ble)} bleeding detectors)")

    if args.pick:
        for name, best in (("live_disease.txt", best_d), ("live_bleeding.txt", best_b)):
            if best:
                path = os.path.join(best["_dir"], "best.pt")
                with open(os.path.join(args.models, name), "w") as f:
                    f.write(path)
                print(f"live demo -> {path}")


if __name__ == "__main__":
    main()
