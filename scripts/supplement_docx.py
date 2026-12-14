"""
supplement_docx.py - Turn the supplement doc's Markdown export into submission/supplement.docx.

Same look as manuscript_docx.py (Times New Roman, black headings, page numbers), but 1.15 line spacing, no line
numbers and A4 portrait with 2 cm side margins, since the supplement is mostly tables. The byline (date and author mention)
is dropped so the file carries no names; placeholders in square brackets stay highlighted in yellow.

Usage:  python scripts/supplement_docx.py supplement.md [--out submission]
Needs:  pip install python-docx
"""

import argparse
import os
import re

from docx import Document
from docx.shared import Cm, Pt

from manuscript_docx import parse_sections, setup, write_blocks

BYLINE = re.compile(r"^\w{3} \d{1,2}, \d{4} · @")


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("markdown")
    ap.add_argument("--out", default="submission")
    args = ap.parse_args()
    md = re.sub(r"&#(\d+);", lambda m: chr(int(m.group(1))), open(args.markdown, encoding="utf-8").read())  # numeric entities from the export
    md = "\n".join(l for l in md.splitlines() if not BYLINE.match(l))

    doc = Document()
    setup(doc, line_numbers=False)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.15
    doc.styles["Normal"].paragraph_format.space_after = Pt(6)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2.0))

    tables = 0
    for level, heading, lines in parse_sections(md):
        if level == 1:
            doc.add_heading(heading, level=0)
        elif level:
            doc.add_heading(heading, level=level - 1)
        tables += sum(1 for i, l in enumerate(lines) if l.startswith("|") and (i == 0 or not lines[i - 1].startswith("|")))
        write_blocks(doc, lines)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "supplement.docx")
    doc.save(path)
    heads = [h for lv, h, _ in parse_sections(md) if lv == 2]
    print(f"[supplement] {path}: {len(heads)} sections ({heads[0][:3]}…{heads[-1][:4]}), {tables} tables")


if __name__ == "__main__":
    main()
