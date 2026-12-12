"""Collect everything Computers in Biology and Medicine (Elsevier Editorial Manager) asks for into one folder.

    python scripts/submission_package.py            # -> submission/CBM_package/

Run after manuscript_docx.py and supplement_docx.py. The folder lives under submission/ (git-ignored),
because Figure 1 shows MOD photographs and must not be committed. Re-running replaces the folder.
"""
import argparse
import os
import shutil

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SUB = os.path.join(ROOT, "submission")
FIG = os.path.join(ROOT, "results", "paper", "figures")

FIGURES = [  # (number, source stem, caption short name); numbered in order of first citation in the text
    (1, os.path.join(SUB, "figures", "Figure1"), "leaked test images beside their training copies"),
    (2, os.path.join(FIG, "fig4_pipeline"), "published protocol against ours (split v1c)"),
    (3, os.path.join(FIG, "fig2_splits"), "same model on six split protocols"),
    (4, os.path.join(FIG, "fig5_sweep"), "four networks x three seeds"),
    (5, os.path.join(FIG, "fig3_coverage"), "coverage against accuracy"),
    (6, os.path.join(FIG, "fig6_external"), "external test on Sri Lankan photographs"),
    (7, os.path.join(FIG, "fig7_leak_dose"), "leak dose-response"),
]


def tif(png, out):
    with Image.open(png) as im:
        im.convert("RGB").save(out, dpi=(300, 300), compression="tiff_lzw")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(SUB, "CBM_package"))
    args = ap.parse_args()
    out = args.out
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "05_figures"))

    copies = [("cover_letter.docx", "01_cover_letter.docx"),
              ("manuscript.docx", "02_manuscript.docx"),
              ("highlights.docx", "03_highlights.docx"),
              ("supplement.docx", "06_supplementary_material.docx")]
    for src, dst in copies:
        shutil.copy2(os.path.join(SUB, src), os.path.join(out, dst))
    ga = os.path.join(SUB, "figures", "graphical_abstract")   # with MOD photographs (scripts/figures_v1c.py)
    if not os.path.exists(ga + ".png"):
        ga = os.path.join(FIG, "graphical_abstract")            # older drawn version in the repository
    tif(ga + ".png", os.path.join(out, "04_graphical_abstract.tif"))
    shutil.copy2(ga + ".pdf", os.path.join(out, "04_graphical_abstract.pdf"))

    rows = []
    for n, stem, name in FIGURES:
        d = os.path.join(out, "05_figures")
        tif(stem + ".png", os.path.join(d, f"Figure{n}.tif"))
        shutil.copy2(stem + ".pdf", os.path.join(d, f"Figure{n}.pdf"))
        with Image.open(stem + ".png") as im:
            w, h = im.size
        rows.append(f"| Figure {n} | {name} | {w} x {h} px ({w / 300 * 25.4:.0f} mm wide at 300 dpi) |")

    with open(os.path.join(out, "README_CHECKLIST.md"), "w", encoding="utf-8") as f:
        f.write(PACKAGE_README.format(figures="\n".join(rows)))
    print(f"[package] {out}")
    for r, _, files in sorted(os.walk(out)):
        for x in sorted(files):
            p = os.path.join(r, x)
            print(f"  {os.path.relpath(p, out):40s} {os.path.getsize(p) / 1e6:6.1f} MB")


PACKAGE_README = """# Submission package: Computers in Biology and Medicine

Upload order in Editorial Manager (item types as Elsevier names them). Rebuild with
`python scripts/submission_package.py` after any change to the manuscript doc.

| File | Editorial Manager item | Status |
|---|---|---|
| 01_cover_letter.docx | Cover Letter | Draft: add names, signature, corresponding author |
| 02_manuscript.docx | Manuscript | Delete the "Draft status" section and the "Submission materials" section; fill author block and declarations |
| 03_highlights.docx | Highlights | Ready (5 bullets, each <= 85 characters) |
| 04_graphical_abstract.tif | Graphical Abstract | Ready (PDF version also here) |
| 05_figures/Figure1-7.tif | Figure | Ready, 300 dpi; PDF versions (vector for Figs 2-7) also here |
| 06_supplementary_material.docx | Supplementary Material | Ready (S1-S11, 25 tables) |
| Declaration of interest | Declaration of Interest Statement | TO DO: make with Elsevier's declaration tool, save here as 07_declaration_of_interest.docx |

Figures:

{figures}

## Still needed from the authors

- Author names, affiliations, corresponding author email, ORCID (title page in 02_manuscript)
- CRediT roles, funding, competing interests, ethics sentence, generative-AI declaration (Declarations section)
- Suggested reviewers: check the three marked [check] for conflicts (enter them in Editorial Manager, not a file)
- Data and code availability: public repository URL and Zenodo DOI
- NFR-EDL [19]: confirm its MOD split (Section 2.1)

## Do not upload

- Anything from data/ (MOD and Sri Lankan images are research-use only)
- *_preview.pdf, *_export.md (working files)
"""

if __name__ == "__main__":
    main()
