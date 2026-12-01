# Data access requests (drafted 2026-12-01)

Ready-to-send texts for the larger oral datasets (see `docs/mouth_dataset_survey.md`). Replace everything in
[square brackets]. Requests are checked by people, so send each one yourself from your **university email**.

## Before you send anything

- [ ] **University email address.** Both Zenodo datasets refuse Gmail/Yahoo accounts. Make the Zenodo account with it.
- [ ] **Your professor agrees to be the PI** (principal investigator). Every request asks for the PI's name, affiliation
      and a link to their staff page. Send them email 0 first.
- [ ] **Ethics:** the public datasets ask you to follow your institution's rules. Recording our own endoscope frames on
      people needs ethics approval before the first recording; ask the professor which committee handles it.
- [ ] **Licences:** all of these are research-only (non-commercial). Sri Lanka and Cairo also forbid redistributing
      modified copies: we may train on them, but never upload the images or crops anywhere (not to GitHub, not to Kaggle).
      `data/` is already excluded from git.

## Tracking

| # | Dataset | How | Sent | Answer |
|---|---|---|---|---|
| 0 | Professor | Email | | |
| 1 | Sri Lanka, 3,000 photos, 714 patients (Zenodo 10664056) | Zenodo "Request access" form | | |
| 2 | MeMoSA, ~30,000 photos (workbench.memosa.my) | Account + request form + data use agreement | | |
| 3 | SMART-OM, 2,469 photos (Sci Data 2026) | Email to the corresponding author | | |
| 4 | Cairo / BDJ 2025 (Zenodo 14571990), optional | Zenodo "Request access" form | | |
| 5 | Rangsit lichen planus (Mendeley n97nsmnrm9) | Email (downloaded 2026-12-01: only a notebook, **no photos**). Needed for disease v10 (`sources_olp.csv`) | | |

---

## 0. Email to your professor (send first)

**Subject:** Supervising data access requests for the oral disease detection project

Dear Professor [Name],

Our mouth disease model now reaches 79.7% test accuracy (82.0% in cross-validation) on the public MOD dataset,
using a leakage-free split. The main limit is data: MOD has only about 500 real photos. Published MOD results of
97–99% appear to come from testing on rotated copies of training photos, which could become a paper.

Three larger research datasets would let us train on about 35,000 photos and test on data from other hospitals:
the Sri Lanka oral cavity set (3,000 photos), MeMoSA (about 30,000) and SMART-OM (2,469). Their access forms ask
for a supervising PI's name, affiliation and staff page link.

Would you agree to be named as PI on these requests? Use would be non-commercial research only; we would not
redistribute any image, and we would cite each dataset. I would also like to ask which ethics committee to approach
before we record our own endoscope images.

The project summary is here: [link to the one-page summary, after sharing it].

Best regards,
[Your name]
[Programme, University]

---

## 1. Sri Lanka oral cavity dataset (Zenodo 10664056)

Where: https://zenodo.org/records/10664056 → log in with your university email → "Request access". The form asks
for intended use (max 250 words), the PI's name and affiliation, and a link to the PI's profile. Answer in 2–3
working days. Licence CC BY-NC-ND 4.0. Cite: Piyarathne et al., Oral Oncology 2024, doi 10.1016/j.oraloncology.2024.106946.

**Intended use (≈190 words):**

> I am a student at [University] working under Professor [PI name] on deep learning for oral lesion detection with
> a low-cost 7 mm USB intraoral endoscope. Our current models are trained on the public MOD dataset (about 500
> photos), which is too small and lacks a healthy class.
>
> We would use your dataset, without modification or redistribution, to (1) train and evaluate a classifier for
> healthy, benign, potentially malignant and malignant oral lesions with patient-level train/test splits, so that
> no patient appears in both; (2) use the lesion annotations to crop close-up regions that resemble endoscope
> views; and (3) test generalisation across datasets from different centres.
>
> Use is strictly non-commercial academic research. Images stay on secured university computers, are never shared
> or uploaded, and only aggregate results are published. Any publication will cite Piyarathne et al., Oral
> Oncology 2024, and the Zenodo record.

PI: [Professor's full name], [Department], [University]
PI profile: [link to the professor's university staff page]

---

## 2. MeMoSA (workbench.memosa.my)

Where: https://workbench.memosa.my → register (university email) → wait for the account approval → submit a
restricted-access request → accept the data use agreement. Licences differ by collection (CC BY 4.0 for Nepal, JSS
India and Peradeniya Sri Lanka; CC BY-NC 4.0 for Trisakti, Saveetha, Universiti Malaya and Malaysian MoH): ask for
all, and treat all as non-commercial. Cite: MeMoSA, Scientific Data 2026, doi 10.1038/s41597-026-06998-7.

**Intended use (≈200 words):**

> Project: Oral lesion screening with a low-cost intraoral endoscope.
> Applicant: [Your name], [Programme], [University]. Supervisor (PI): Professor [PI name], [Department].
>
> We develop deep learning models that screen for oral lesions in live video from a 7 mm USB endoscope. Our
> models are currently limited by small public datasets. We request MeMoSA images and their lesion-category labels
> for three purposes:
>
> 1. Self-supervised pretraining of an image encoder on oral photographs, so it learns oral tissue appearance
>    before being fine-tuned on smaller labelled sets.
> 2. Training and evaluating a classifier for no lesion, benign, potentially malignant and malignant lesions, with
>    person-level splits so no participant appears in both training and test data.
> 3. Testing how models trained on one centre or country generalise to others.
>
> Use is non-commercial academic research only, under the data use agreement. Data will be stored on secured
> university computers, accessed only by the project team, never redistributed, and deleted when the project ends
> if the agreement requires it. Publications will report aggregate results only and cite the MeMoSA data
> descriptor (Scientific Data 2026) and its funders as requested.

---

## 3. SMART-OM (email to the corresponding author)

Paper: Scientific Data 2026, doi 10.1038/s41597-026-06954-5 (preprint: Research Square rs-7828390). First open the
paper's "Data availability" section: if it names a repository or form, use that with the text below. Otherwise
email the corresponding author (address in the paper's author list).

**Subject:** Research access request: SMART-OM oral image dataset

Dear Dr [Corresponding author's surname],

I am a student at [University], supervised by Professor [PI name], working on deep learning for oral lesion
screening with a low-cost 7 mm USB intraoral endoscope. Your SMART-OM dataset, with its region and lesion
annotations from 331 subjects, would be very valuable for our work.

We would like to use it, for non-commercial academic research only, to:
- train and evaluate a classifier for healthy, normal-variant, potentially malignant and malignant mucosa, with
  subject-level splits;
- use the lesion outlines to make close-up crops that resemble endoscope views;
- test generalisation between SMART-OM and other public oral datasets from different centres.

The data would be stored on secured university computers, never redistributed, and every publication would cite
your Scientific Data article. We are happy to sign a data use agreement and to share our results with you.

Could you let me know how to obtain access?

Best regards,
[Your name]
[Programme, Department, University]
[University email]
Supervisor: Professor [PI name], [profile link]

---

## 4. Cairo / BDJ 2025 dataset (Zenodo 14571990), optional

Where: https://zenodo.org/records/14571990 (a newer version may exist: check "latest") → log in with your university
email → "Request access". The form asks for intended use (max 250 words: purpose, method, scope), the PI's full
name and affiliation, a link to the PI's profile, and confirmation that you will cite the paper. Contact on the page:
Noran Ayman, Faculty of Dentistry, Cairo University. Cite: Br Dent J 2025, doi 10.1038/s41415-025-9007-6.
The page states non-commercial use and no redistributed modified versions; its licence field says CC BY 4.0 (the
two conflict, so follow the stricter terms).

**Intended use (≈170 words):**

> Purpose: oral lesion screening with a low-cost 7 mm USB intraoral endoscope (student project at [University],
> supervised by Professor [PI name]).
>
> Method: we will train and evaluate deep learning models that classify oral photographs as normal, low-risk or
> high-risk, using your LabelMe annotations, with patient-level splits so no patient appears in both training and
> test data. We will also test how models trained on other public oral datasets generalise to yours, as an
> external validation set from a different centre.
>
> Scope: non-commercial academic research only. Images are used in their original form (only resized or cropped in
> memory for training), stored on secured university computers, never redistributed, and only aggregate results
> are published. We confirm that every publication will cite Ayman et al., British Dental Journal 2025, and this
> Zenodo record, and that we follow our institution's ethics and privacy rules.

---

## 5. Rangsit oral lichen planus (Mendeley n97nsmnrm9)

Open download, CC BY 4.0: https://data.mendeley.com/datasets/n97nsmnrm9 → "Download All". The page mentions 1,346
clinical photos (747 lichen planus, 599 other), but its files may hold only code and extracted features (`.npy`).
Check the zip first. **Only if there are no photos**, email one of the authors (Chulalongkorn University, Rangsit
University; corresponding author in the linked paper):

**Subject:** Request for the original photographs of your oral lichen planus dataset

Dear Dr [Surname],

Thank you for publishing your oral lichen planus dataset on Mendeley Data (doi 10.17632/n97nsmnrm9.2). The download
contains the extracted features but not the 1,346 clinical photographs described.

I am a student at [University], supervised by Professor [PI name], working on oral lesion detection with a low-cost
intraoral endoscope. Our lichen planus class has only about 80 photos, so your images would help a lot. Could you
share the original photographs for non-commercial research? We would not redistribute them and would cite your
dataset and article in any publication.

Best regards,
[Your name]
[Programme, University]
[University email]
