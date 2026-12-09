# Preprint plan (2026-12-09)

Plan: post a preprint on the day the manuscript goes to *Computers in Biology and Medicine*.

## Recommendation: arXiv, eess.IV primary, cs.CV cross-list

| | arXiv | medRxiv |
|---|---|---|
| Fit | eess.IV covers "analysis ... of images ... in a wide variety of applications", including recognition. cs.CV covers pattern recognition. Leakage and benchmark papers on medical images commonly go here. | Health sciences. A methods and benchmark audit on public data may be judged out of scope or need clinical framing. **[check the medRxiv FAQ]** |
| First submission | Needs **endorsement** for each category ("arXiv requires that users be endorsed before submitting their first paper to arXiv or a new category"). An author who has published in eess.IV or cs.CV can endorse, or an existing paper plus an institutional e-mail can qualify. | No endorsement, but manual screening (usually days). **[check]** |
| Statements | None required beyond the paper itself. | Data availability statement required at submission; ethics, funding and competing-interest declarations. **[check the exact list on medRxiv]** |
| Speed | Usually announced the next working day. | Slower: screened by hand. |

**Why arXiv:** the paper is about evaluation methodology, not a clinical result. arXiv's audience (people training on MOD) is the one the paper wants to reach. It also avoids a scope rejection on the day of submission.

## Steps

1. **Endorsement, now (not on the day):** find which author already has an eess.IV or cs.CV paper. If none, ask a colleague who has one to endorse.
2. **Journal policy:** in CBM's Guide for Authors (sciencedirect.com, "Guide for authors" > "Preprints"), check that a preprint is allowed and whether it must be named at submission. Elsevier journals generally allow preprints posted before submission. **[confirm on the page; the page blocked automated access]**
3. **Licence:** CC BY 4.0 is the usual choice and is compatible with later publication. The arXiv licence cannot be changed after posting. **[confirm CBM accepts a CC BY preprint]**
4. **Files:** the manuscript PDF from `submission/manuscript.docx` (without line numbers and placeholders), plus the supplement as an appendix or a second file. No MOD or Sri Lankan images unless their terms allow it, which includes Figure 1.
5. **Metadata:**
   - Title: as in the manuscript.
   - Abstract: the 250-word version. arXiv's limit is 1,920 characters, so check the length; the 250-word version is about 1,540 characters without the section labels.
   - Comments field: "Submitted to Computers in Biology and Medicine. Code, split and predictions: <repository URL>".
   - Categories: eess.IV (primary), cs.CV, cs.LG (cross-lists).
   - MSC/ACM classes are not needed.
6. **After posting:** put the arXiv ID in the cover letter, in the data availability statement and in the repository README.

## Still for the authors

- [ ] Endorser identified
- [ ] CBM preprint policy and licence checked on the Guide for Authors page
- [ ] medRxiv considered and rejected (or chosen) after reading its FAQ
- [ ] Repository public with a DOI (Zenodo) before posting, so the preprint can cite it

Sources read on 2026-12-09: [arXiv endorsement](https://info.arxiv.org/help/endorsement.html), [arXiv category taxonomy](https://arxiv.org/category_taxonomy), [medRxiv help (search snippet)](https://medrxiv.org/node/24). The CBM Guide for Authors and the medRxiv FAQ refused automated access (HTTP 403).
