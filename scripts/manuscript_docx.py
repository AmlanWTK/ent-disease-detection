"""
manuscript_docx.py - Turn the manuscript's Markdown export into submission files for Computers in Biology and Medicine.

Input: the manuscript doc exported as Markdown (doc menu -> Export -> Markdown). Output (default submission/):

  manuscript.docx     title page (title, author placeholders, word counts), abstract, keywords, main text, declarations,
                      references; Times New Roman 12 pt, double spacing, continuous line numbers, page numbers
  highlights.docx     the highlights (separate file, as Elsevier asks), each checked against the 85-character limit
  cover_letter.docx   the cover letter draft

Left out of the manuscript: the draft-status box, the figures-and-supplement status table, the "Submission materials"
part, the byline and the reference-check note. Placeholders in square brackets ([PENDING ...], [To add], [confirm])
are kept and highlighted in yellow so none is missed.

Usage:  python scripts/manuscript_docx.py manuscript.md [--out submission]
Needs:  pip install python-docx
"""

import argparse
import json
import os
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

SKIP_SECTIONS = ("Draft status", "Figures and supplementary material", "Submission materials")
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\(<[^>]+>\)|\[[^\]]+\]\([^)]+\))")
PLACEHOLDER = re.compile(r"\[(PENDING|To add|to add|confirm|Confirm|Authors to confirm|Add one|Check|Corresponding|repository URL|email)[^\]]*\]")


def unescape(t):
    return re.sub(r"\\([\[\]\*_`#\-|.()~+!<>{}])", r"\1", t)


def add_runs(par, text, bold=False, italic=False):
    text = unescape(text)
    for piece in INLINE.split(text):
        if not piece:
            continue
        b, i, mono = bold, italic, False
        if piece.startswith("**") and piece.endswith("**"):
            piece, b = piece[2:-2], True
        elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            piece, i = piece[1:-1], True
        elif piece.startswith("`") and piece.endswith("`"):
            piece, mono = piece[1:-1], True
        elif piece.startswith("[") and "](" in piece:
            label, url = piece[1:].split("](", 1)
            if url.startswith("<"):                      # [text](<url with brackets>)
                url = url[1:-2] + ")"
            piece = label if label == url[:-1] else f"{label} ({url[:-1]})"
        pos = 0
        for m in list(PLACEHOLDER.finditer(piece)) + [None]:
            end = m.start() if m else len(piece)
            if end > pos:
                r = par.add_run(piece[pos:end])
                r.bold, r.italic = b, i
                if mono:
                    r.font.name = "Courier New"
            if m:
                r = par.add_run(m.group(0))
                r.bold, r.italic = True, i
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
                pos = m.end()


def setup(doc, line_numbers=True):
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.font.size = Pt(12)
    st.paragraph_format.line_spacing = 2.0
    st.paragraph_format.space_after = Pt(0)
    for name in ("Heading 1", "Heading 2", "Heading 3", "Title"):
        h = doc.styles[name]
        h.font.name = "Times New Roman"
        rf = h.element.get_or_add_rPr().get_or_add_rFonts()
        for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(k), "Times New Roman")
        for k in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(k)) is not None:
                del rf.attrib[qn(k)]
        h.font.color.rgb = RGBColor(0, 0, 0)
        h.font.bold = True
        h.font.size = Pt({"Title": 16, "Heading 1": 14, "Heading 2": 13, "Heading 3": 12}[name])
    sect = doc.sections[0]
    if line_numbers:
        ln = OxmlElement("w:lnNumType")
        ln.set(qn("w:countBy"), "1")
        ln.set(qn("w:restart"), "continuous")
        sect._sectPr.append(ln)
    p = sect.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        r = p.add_run()
        if kind:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), kind)
            r._r.append(fc)
        else:
            it = OxmlElement("w:instrText")
            it.text = text
            r._r.append(it)


def parse_sections(md):
    """[(level, heading, [lines])]"""
    out, cur = [], [0, "", []]
    for line in md.splitlines():
        m = re.match(r"^(#{1,3}) (.*)$", line)
        if m:
            out.append(tuple(cur))
            cur = [len(m.group(1)), unescape(m.group(2)).strip(), []]
        else:
            cur[2].append(line)
    out.append(tuple(cur))
    return out


def write_blocks(doc, lines):
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip())[1:-1]]
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            ncol = max(len(r) for r in rows)
            t = doc.add_table(rows=len(rows), cols=ncol)
            t.style = "Table Grid"
            for ri, r in enumerate(rows):
                for ci in range(ncol):
                    cell = t.cell(ri, ci)
                    cell.paragraphs[0].paragraph_format.line_spacing = 1.0
                    add_runs(cell.paragraphs[0], r[ci] if ci < len(r) else "", bold=(ri == 0))
                    for run in cell.paragraphs[0].runs:
                        run.font.size = Pt(9)
            doc.add_paragraph()
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.) (.*)$", line)
        if m:
            if m.group(2)[0].isdigit():      # keep the number as text: Word's auto-numbering would run on
                par = doc.add_paragraph()     # across lists and shift the reference numbers
                par.paragraph_format.left_indent = Pt(24)
                par.paragraph_format.first_line_indent = Pt(-24)
                add_runs(par, m.group(2) + "\t" + m.group(3))
            else:
                add_runs(doc.add_paragraph(style="List Bullet"), m.group(3))
            i += 1
            continue
        add_runs(doc.add_paragraph(), line)
        i += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("markdown")
    ap.add_argument("--out", default="submission")
    ap.add_argument("--authors", default=os.path.join("submission", "authors.json"),
                    help="author list (kept out of git); placeholders are used if the file is missing")
    args = ap.parse_args()
    md = re.sub(r"&#(\d+);", lambda m: chr(int(m.group(1))), open(args.markdown, encoding="utf-8").read())  # numeric entities from the export
    secs = parse_sections(md)
    os.makedirs(args.out, exist_ok=True)
    title = next(h for lvl, h, _ in secs if lvl == 1)

    def body(name):
        return next((ls for lvl, h, ls in secs if h.startswith(name)), [])

    def words(lines):
        return len(re.sub(r"[*`#\\|]", " ", " ".join(lines)).split())

    # ---- manuscript
    doc = Document()
    setup(doc)
    doc.add_paragraph(title, style="Title")
    au = json.load(open(args.authors, encoding="utf-8")) if os.path.exists(args.authors) else None
    if au:
        p = doc.add_paragraph()
        for k, a in enumerate(au["authors"]):
            p.add_run(a["name"])
            sup = p.add_run(",".join("abcdefghijklmnopqrstuvwxyz"[x - 1] for x in a["aff"]) + ("*" if a.get("corresponding") else ""))
            sup.font.superscript = True
            if k < len(au["authors"]) - 1:
                p.add_run(", ")
        for k, aff in enumerate(au["affiliations"], 1):
            p = doc.add_paragraph()
            p.add_run("abcdefghijklmnopqrstuvwxyz"[k - 1]).font.superscript = True   # CBM: lowercase superscript letters
            p.add_run(" " + aff)
        ca = next(a for a in au["authors"] if a.get("corresponding"))
        add_runs(doc.add_paragraph(), f"*Corresponding author: {ca['name']}, {au['affiliations'][ca['aff'][0] - 1]}. "
                                      f"E-mail: {au['corresponding_email']}")
    else:
        for t in ("[Author names, with superscript affiliation letters]", "[Affiliations]",
                  "Corresponding author: [name, postal address, e-mail]"):
            add_runs(doc.add_paragraph(), t)
    skip, main_words, in_main = False, 0, False
    abstract_words = words([l for l in body("Abstract") if not l.lstrip("*_ ").startswith("Keywords")])
    doc.add_page_break()
    for lvl, h, lines in secs:
        if lvl <= 1:
            continue
        if lvl == 2:
            skip = h.startswith(SKIP_SECTIONS)
            in_main = h[:1].isdigit()
        if skip:
            continue
        if h == "References":
            doc.add_page_break()
            lines = [l for l in lines if not l.startswith(("Checked against Crossref", "Still to add"))]
        doc.add_heading(h, level=min(lvl - 1, 3))
        if in_main:
            main_words += words(lines)
        write_blocks(doc, lines)
    if abstract_words > 250:                       # counts go to the build log only, not into the manuscript
        print(f"[docx] WARNING: the abstract has {abstract_words} words (CBM limit 250)")
    doc.save(os.path.join(args.out, "manuscript.docx"))
    print(f"[docx] manuscript.docx: abstract {abstract_words} words, main text {main_words} words")

    # ---- highlights
    hl = [re.sub(r"^[-*] ", "", l).strip() for l in body("Highlights") if re.match(r"^[-*] ", l)]
    d = Document()
    setup(d, line_numbers=False)
    d.add_heading("Highlights", level=1)
    for h in hl:
        add_runs(d.add_paragraph(style="List Bullet"), h)
        flag = "OK" if len(h) <= 85 else "TOO LONG"
        print(f"[docx] highlight {len(h):3d} chars {flag}: {h}")
    d.save(os.path.join(args.out, "highlights.docx"))

    # ---- cover letter
    cl = body("Cover letter")
    if au:
        ca = next(a for a in au["authors"] if a.get("corresponding"))
        sig = f"{ca['name']}, on behalf of all authors\n{au['affiliations'][ca['aff'][0] - 1]}\n{au['corresponding_email']}"
        cl = [sig if "Corresponding author, affiliation, email" in l else l for l in cl]
    d = Document()
    setup(d, line_numbers=False)
    # one page: 11 pt, single spacing, 2.2 cm margins, no page number
    d.styles["Normal"].font.size = Pt(11)
    d.styles["Normal"].paragraph_format.line_spacing = 1.0
    d.styles["Normal"].paragraph_format.space_after = Pt(6)
    for sec in d.sections:
        sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Pt(62)
        for fp in sec.footer.paragraphs:
            fp._p.getparent().remove(fp._p)
    write_blocks(d, cl)
    for para in d.paragraphs:                      # body text justified; greeting, sign-off and signature stay left
        if len(para.text) > 120 and "@" not in para.text:
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    d.save(os.path.join(args.out, "cover_letter.docx"))
    print(f"[docx] wrote {args.out}/manuscript.docx, highlights.docx, cover_letter.docx")


if __name__ == "__main__":
    sys.exit(main())
