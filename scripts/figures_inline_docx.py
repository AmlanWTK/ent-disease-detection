"""Review copy of the manuscript: place each figure and its caption after the first paragraph that cites it.

python scripts/figures_inline_docx.py submission/CBM_package/02_manuscript.docx submission/CBM_package/05_figures \
    submission/preview/02_manuscript_with_figures.docx
"""
import copy
import io
import re
import sys

import docx
from docx.shared import Mm
from PIL import Image

src, figdir, out = sys.argv[1:4]
d = docx.Document(src)
ps = d.paragraphs
caps = {}
for i, p in enumerate(ps):
    m = re.match(r"Figure (\d)\.", p.text)
    if m:
        caps.setdefault(int(m.group(1)), (i, p))
body = ps[:min(i for i, _ in caps.values())]
placed = {n: next((p for p in body if not p.text.startswith(("Figure ", "Table "))
                   and re.search(rf"Figure {n}(?![0-9])", p.text)), None) for n in caps}
missing = [n for n, p in placed.items() if p is None]
if missing:
    sys.exit(f"figures not cited in the text: {missing}")
sec = d.sections[0]
width = sec.page_width - sec.left_margin - sec.right_margin
for n in sorted(placed, reverse=True):
    anchor = placed[n]
    anchor._p.addnext(copy.deepcopy(caps[n][1]._p))
    buf = io.BytesIO()
    im = Image.open(f"{figdir}/Figure{n}.tif").convert("RGB")
    im.save(buf, "PNG", dpi=(300, 300))
    buf.seek(0)
    pic = d.add_paragraph()
    pic.alignment = 1
    pic.add_run().add_picture(buf, width=min(width, int(Mm(200) * im.width / im.height)))
    anchor._p.addnext(pic._p)
d.save(out)
print(f"[figures] placed {len(placed)} figures -> {out}")
