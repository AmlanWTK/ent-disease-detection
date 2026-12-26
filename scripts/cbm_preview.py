"""Typeset preview of the manuscript in Elsevier's two-column journal layout (elsarticle, 5p), to see roughly
how the published CBM article will look and how many pages it will take. NOT a submission file.

    python scripts/cbm_preview.py submission/manuscript_export.md --figures submission/CBM_package/05_figures \
        --out submission/cbm_preview

Needs tectonic (brew install tectonic); it fetches elsarticle on first use. Writes cbm_preview.tex and .pdf.
Authors are shown as a placeholder; the byline of the docs export is dropped.
"""
import argparse
import re
import subprocess
from pathlib import Path

SKIP_FROM = ("Figure captions", "Figures and supplementary material", "Submission materials")


def esc(s):
    """Markdown inline -> LaTeX."""
    keep = []

    def stash(x):
        keep.append(x)
        return f"\x00{len(keep) - 1}\x00"

    # markdown escapes first
    s = re.sub(r"\\([\[\]\*_`#\-|.()~+!<>{}])", lambda m: stash(texchar(m.group(1))), s)
    # links [text](url)
    s = re.sub(r"\[([^\]]+)\]\(<(https?://[^>]+)>\)", lambda m: stash(r"\href{" + m.group(2).replace("%", r"\%").replace("#", r"\#")
                                                                            + "}{" + breakable(m.group(1)) + "}"), s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", lambda m: stash(r"\href{" + m.group(2).replace("%", r"\%").replace("#", r"\#")
                                                                          + "}{" + breakable(m.group(1)) + "}"), s)
    s = re.sub(r"(?<![({])(https?://[^\s)]+[^\s).,;])", lambda m: stash(r"\url{" + m.group(1).replace("%", r"\%").replace("#", r"\#") + "}"), s)
    s = re.sub(r"`([^`]+)`", lambda m: stash(r"\texttt{" + plain(m.group(1)) + "}"), s)
    s = plain(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s)
    s = s.replace("10⁻⁴", r"10$^{-4}$").replace("⁻", r"$^{-}$").replace("⁴", r"$^{4}$")
    return re.sub("\x00(\\d+)\x00", lambda m: keep[int(m.group(1))], s)


def breakable(t):
    """Link text such as doi:10.1016/... may break after / . - _ :"""
    return "".join(plain(c) + (r"\allowbreak{}" if c in "/.-_:" else "") for c in t)


def texchar(c):
    return {"#": r"\#", "_": r"\_", "~": r"\textasciitilde{}", "{": r"\{", "}": r"\}", "<": r"\textless{}",
            ">": r"\textgreater{}", "|": r"\textbar{}"}.get(c, c)


def plain(s):
    out = []
    for c in s:
        out.append({"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}.get(c, c))
    return "".join(out)


def table(rows, caption):
    head = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    body = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows[2:]]
    n = len(head)
    spec = "".join([">{\\raggedright\\arraybackslash}X"] * n)
    lines = [r"\begin{table*}[!t]", r"\footnotesize", r"\caption*{" + esc(caption) + "}",
             r"\begin{tabularx}{\textwidth}{" + spec + "}", r"\toprule",
             " & ".join(r"\textbf{" + esc(h) + "}" for h in head) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(c) for c in (r + [""] * n)[:n]) + r" \\" for r in body]
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table*}"]
    return "\n".join(lines)


def authors_tex(path):
    if not Path(path).exists():
        return r"\author{[Authors and affiliations to be added]}"
    import json
    au = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for x in au["authors"]:
        refs = ",".join(f"a{n}" for n in x["aff"])
        out.append(rf"\author[{refs}]{{{plain(x['name'])}" + (r"\corref{cor1}" if x.get("corresponding") else "") + "}")
    out += [rf"\affiliation[a{k}]{{organization={{{plain(t)}}}}}" for k, t in enumerate(au["affiliations"], 1)]
    out.append(rf"\cortext[cor1]{{Corresponding author. E-mail: {plain(au['corresponding_email'])}}}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("md")
    ap.add_argument("--figures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--authors", default=str(Path("submission") / "authors.json"))
    a = ap.parse_args()
    text = Path(a.md).read_text(encoding="utf-8")
    lines = text.splitlines()
    title = lines[0].lstrip("# ").strip()

    # figure captions
    caps = {}
    for l in lines:
        m = re.match(r"\*\*Figure (\d+)\.\*\*\s*(.*)", l)
        if m:
            caps[int(m.group(1))] = m.group(2)

    # split into sections
    abstract, keywords, body = [], "", []
    sec = None
    for l in lines[1:]:
        h = re.match(r"^(#{2,3})\s+(.*)", l)
        if h:
            name = h.group(2).strip()
            if h.group(1) == "##" and name.startswith(SKIP_FROM):
                break
            sec = name
            if name == "Abstract":
                continue
            body.append(l)
            continue
        if sec is None:
            continue                      # byline etc.
        if sec == "Abstract":
            if l.startswith("**Keywords:**"):
                keywords = l.split("**Keywords:**", 1)[1].strip()
            elif l.strip():
                abstract.append(l)
            continue
        body.append(l)

    out, placed = [], set()
    i = 0
    in_refs = False
    pending_caption = None

    def place_figures(par):
        res = []
        for n in sorted({int(x) for x in re.findall(r"Figure (\d+)", par)}):
            if n in caps and n not in placed and (Path(a.figures) / f"Figure{n}.pdf").exists():
                placed.add(n)
                res.append(r"\begin{figure*}[!t]\centering"
                           rf"\includegraphics[width=\textwidth,height=0.42\textheight,keepaspectratio]{{{Path(a.figures).resolve()}/Figure{n}.pdf}}"
                           rf"\caption*{{\textbf{{Figure {n}.}} {esc(caps[n])}}}\end{{figure*}}")
        return res

    while i < len(body):
        l = body[i]
        h = re.match(r"^(#{2,3})\s+(.*)", l)
        if h:
            name = h.group(2).strip()
            in_refs = name == "References"
            if h.group(1) == "##":
                name = re.sub(r"^(\d+) ", r"\1. ", name)
                out.append(r"\section*{" + esc(name) + "}")
            else:
                out.append(r"\subsection*{" + esc(name) + "}")
            i += 1
            continue
        if not l.strip():
            i += 1
            continue
        if l.startswith("|"):
            rows = []
            while i < len(body) and body[i].startswith("|"):
                rows.append(body[i])
                i += 1
            out.append(table(rows, pending_caption or ""))
            pending_caption = None
            continue
        if re.match(r"\*\*Table \d+\.\*\*", l):
            pending_caption = l
            i += 1
            continue
        if re.match(r"^(- |\d+\. )", l):
            ordered = bool(re.match(r"^\d+\. ", l))
            items = []
            while i < len(body) and re.match(r"^(- |\d+\. )", body[i]):
                items.append(re.sub(r"^(- |\d+\. )", "", body[i]))
                i += 1
            if in_refs:
                out.append(r"\begin{footnotesize}\begin{enumerate}[label={[\arabic*]},leftmargin=*,itemsep=0pt]")
            else:
                out.append(r"\begin{" + ("enumerate" if ordered else "itemize") + r"}[leftmargin=*,itemsep=1pt,topsep=2pt]")
            out += [r"\item " + esc(t) for t in items]
            out.append(r"\end{enumerate}\end{footnotesize}" if in_refs else r"\end{" + ("enumerate" if ordered else "itemize") + "}")
            continue
        if in_refs and l.startswith("Checked against Crossref"):
            i += 1
            continue
        eq = re.match(r"^(.*?),?\s{2,}\((\d)\)\s*$", l)
        if eq:
            out.append(r"\begin{equation*}\parbox{0.86\columnwidth}{\centering " + esc(eq.group(1).strip()).replace("  ", r"\quad ") + r"}\tag{" + eq.group(2) + "}\\end{equation*}")
            i += 1
            continue
        out.append(esc(l) + "\n")
        out += place_figures(l)
        i += 1

    tex = r"""\documentclass[5p,a4paper]{elsarticle}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage{amsmath,graphicx,booktabs,tabularx,enumitem,caption}
\usepackage{xurl}
\usepackage[hidelinks]{hyperref}
\emergencystretch=1.5em
\captionsetup{font=footnotesize,labelformat=empty,justification=justified,singlelinecheck=false}
\setlength{\tabcolsep}{3pt}
\journal{Computers in Biology and Medicine}
\begin{document}
\begin{frontmatter}
\title{""" + esc(title) + r"""}
""" + authors_tex(a.authors) + r"""
\begin{abstract}
""" + "\n\n".join(esc(p) for p in abstract) + r"""
\end{abstract}
\begin{keyword}
""" + esc(keywords).replace("; ", r" \sep ") + r"""
\end{keyword}
\end{frontmatter}
""" + "\n".join(out) + "\n\\end{document}\n"
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "cbm_preview.tex").write_text(tex, encoding="utf-8")
    r = subprocess.run(["tectonic", "--keep-logs", "cbm_preview.tex"], cwd=od, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("tectonic failed")
    print(f"[cbm] wrote {od}/cbm_preview.pdf; figures placed: {sorted(placed)}")


if __name__ == "__main__":
    main()
