"""
leak_dose_figure.py - Figure and effect table for the leak dose-response experiment (scripts/leak_dose.py).

Effect on the leaked photographs: accuracy of a leak run on its leaked test photographs minus the accuracy of the
no-leak run of the same seed on the SAME photographs (a within-photo, within-seed comparison; the no-leak run is the
placebo). Spill-over: the same difference on the photographs that were not leaked.

Writes results/paper/leak_dose/effects.md, effects.json and results/paper/figures/fig7_leak_dose.{png,pdf,tif}.
Usage (repo root):  python scripts/leak_dose_figure.py
"""
import csv
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results", "paper", "leak_dose")
FIG = os.path.join(REPO, "results", "paper", "figures", "fig7_leak_dose")
SEEDS, FRACS, TYPES = (42, 43, 44), ("010", "025", "050", "100"), ("dihedral", "distorted")
LABEL = {"dihedral": "Mirror, flip, 90°/180° copies", "distorted": "±20°, shear, zoom copies"}
COLOR = {"dihedral": "#2a6fdb", "distorted": "#d9822b", "none": "#555555"}


def norm(p):
    return os.path.normpath(p.replace("\\", "/"))


def preds(name):
    with open(os.path.join(RES, "runs", name, "test_predictions.csv"), newline="", encoding="utf-8") as f:
        return {norm(r["path"]): r["true"] == r["pred"] for r in csv.DictReader(f)}


def acc(d, keys):
    v = [d[k] for k in keys]
    return 100 * sum(v) / len(v) if v else None


def main():
    rows = []
    for s in SEEDS:
        base = preds(f"f000_none_s{s}")
        for f in FRACS:
            for t in TYPES:
                n = f"f{f}_{t}_s{s}"
                run = preds(n)
                with open(os.path.join(RES, "runs", n, "leaked_photos.json")) as fh:
                    leak = {norm(p) for p in json.load(fh)}
                other = [k for k in run if k not in leak]
                lk = [k for k in run if k in leak]
                rows.append({"run": n, "seed": s, "fraction": int(f) / 100, "copy_type": t, "n_leaked": len(lk),
                             "acc_all": acc(run, run), "acc_all_base": acc(base, run),
                             "leaked_run": acc(run, lk), "leaked_base": acc(base, lk),
                             "other_run": acc(run, other), "other_base": acc(base, other)})
    for r in rows:
        r["effect_leaked"] = r["leaked_run"] - r["leaked_base"]
        r["spill_other"] = None if r["other_run"] is None else r["other_run"] - r["other_base"]

    lines = ["# Leak dose-response: effect on the leaked photographs", "",
             "Effect = accuracy of the leak run on its leaked test photographs minus accuracy of the no-leak run of "
             "the same seed on the same photographs. Spill-over = the same difference on the test photographs that "
             "were not leaked. Mean over seeds 42-44 (per-seed values in effects.json).", "",
             "| Leaked share | Copy type | Leaked photos | Accuracy before → after (leaked photos) | Effect (points) | "
             "Spill-over on other photos (points) |", "|---|---|---|---|---|---|"]
    m = statistics.mean
    for f in FRACS:
        for t in TYPES:
            g = [r for r in rows if r["fraction"] == int(f) / 100 and r["copy_type"] == t]
            sp = [r["spill_other"] for r in g if r["spill_other"] is not None]
            lines.append(f"| {int(f)}% | {LABEL[t]} | {g[0]['n_leaked']} | {m(r['leaked_base'] for r in g):.1f}% → "
                         f"{m(r['leaked_run'] for r in g):.1f}% | {m(r['effect_leaked'] for r in g):+.1f} "
                         f"({', '.join('%+.0f' % r['effect_leaked'] for r in g)}) | "
                         + (f"{m(sp):+.1f}" if sp else "–") + " |")
    allfx = [r["effect_leaked"] for r in rows]
    sp = [r["spill_other"] for r in rows if r["spill_other"] is not None]
    lines += ["", f"- Effect on leaked photos, all 24 leak runs: mean {m(allfx):+.1f} points "
                  f"(range {min(allfx):+.1f} to {max(allfx):+.1f}); positive in {sum(x > 0 for x in allfx)} of 24.",
              f"- Spill-over on non-leaked photos, 18 partial-leak runs: mean {m(sp):+.1f} points "
              f"(range {min(sp):+.1f} to {max(sp):+.1f})."]
    with open(os.path.join(RES, "effects.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(RES, "effects.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    print("\n".join(lines))

    # ---- figure: (a) accuracy on all 62 vs leaked share; (b) leaked vs other photos within the same runs
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.48, 3.0))
    base_all = [acc(preds(f"f000_none_s{s}"), preds(f"f000_none_s{s}")) for s in SEEDS]
    for t, dx in (("dihedral", -0.012), ("distorted", 0.012)):
        xs, ys = [0.0], [m(base_all)]
        for s_i, s in enumerate(SEEDS):
            a.scatter(0 + dx, base_all[s_i], s=9, color=COLOR[t], alpha=0.35, linewidths=0)
        for f in FRACS:
            g = [r for r in rows if r["fraction"] == int(f) / 100 and r["copy_type"] == t]
            for r in g:
                a.scatter(r["fraction"] + dx, r["acc_all"], s=9, color=COLOR[t], alpha=0.35, linewidths=0)
            xs.append(int(f) / 100)
            ys.append(m(r["acc_all"] for r in g))
        a.plot([x + dx for x in xs], ys, "-o", color=COLOR[t], lw=1.6, ms=4, label=LABEL[t])
    a.set_xticks([0, 0.1, 0.25, 0.5, 1.0], ["0", "10", "25", "50", "100"])
    a.set_xlabel("Test photographs with copies in training (%)")
    a.set_ylabel("Test accuracy, all 62 photographs (%)")
    a.set_ylim(50, 102)
    a.legend(frameon=False, loc="lower right")
    a.set_title("(a) Accuracy rises with the leaked share", loc="left", fontsize=8.5)

    cats = ["10", "25", "50"]
    width = 0.2
    for i, f in enumerate(cats):
        for j, t in enumerate(TYPES):
            g = [r for r in rows if r["fraction"] == int(f) / 100 and r["copy_type"] == t]
            x0 = i + (j - 0.5) * 2.2 * width
            for k, (key, hatch) in enumerate((("leaked_run", None), ("other_run", "///"))):
                x = x0 + (k - 0.5) * width
                b.bar(x, m(r[key] for r in g), width=width * 0.92, color=COLOR[t] if k == 0 else "white",
                      edgecolor=COLOR[t], hatch=hatch, linewidth=1)
                for r in g:
                    b.scatter(x, r[key], s=6, color="#222222", zorder=3, linewidths=0)
    b.axhline(m(base_all), color=COLOR["none"], lw=1, ls="--")
    b.text(-0.5, m(base_all) + 1.5, "no leak", color=COLOR["none"], fontsize=7, ha="left")
    b.set_xticks(range(len(cats)), [f"{c}%" for c in cats])
    b.set_xlabel("Test photographs with copies in training")
    b.set_ylabel("Accuracy within the same model (%)")
    b.set_ylim(0, 118)
    b.set_yticks(range(0, 101, 20))
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(facecolor="#888888", edgecolor="#888888", label="leaked photos"),
                      Patch(facecolor="white", edgecolor="#888888", hatch="///", label="other photos")],
             frameon=False, loc="upper center", ncol=2, fontsize=7)
    b.set_title("(b) Leaked against other test photographs", loc="left", fontsize=8.5)
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG + ".png", dpi=300)
    fig.savefig(FIG + ".pdf")
    fig.savefig(FIG + ".tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    print("figure:", FIG + ".png")


if __name__ == "__main__":
    main()
