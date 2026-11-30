# Mouth datasets for live disease detection: survey (2026-11-29)

Goal: run detection live on our device's camera. That requires:

1. **Domain match.** Training photos should look like our camera's frames: smartphone-style, flash or ring light, whole mouth in frame, some blur. Web images and DSLR macro shots transfer badly.
2. **Localisation labels.** Live detection needs boxes or masks so the model can say where the lesion is and handle frames with no lesion. Image-level labels only train a classifier.
3. **A large "normal / no lesion" class.** Most live frames show healthy tissue. If the model has never seen normal mucosa, it will report disease in every frame.
4. **Patient-level splits.** Several images per patient must never be split across train and test. This is the same leakage problem we found in the Chile ear set.

## Our camera: mini USB endoscope (5.5 / 7 mm), and what it changes

These are UVC borescope cameras. Typical specs (check ours): 640×480 to 1280×720, fixed focus around 3–8 cm, a ring of 6–8 white LEDs at the tip, and a field of view of roughly 60–70°. In the mouth this means:

- **Each frame shows a small patch** (one tooth, a few cm² of cheek or tongue), not the whole mouth. All the public mucosa datasets are whole-mouth phone shots, so their lesions appear much smaller in the frame than ours will.
- **The image looks different.** Point-source LED glare on wet mucosa, strong vignetting, a colour cast, blur outside the focus range, barrel distortion, low resolution and JPEG/MJPEG artefacts.
- **Distance changes everything.** Moving the probe changes framing, brightness and focus from frame to frame, so the model has to work across scales.

Consequences for data:

1. **Outlines or boxes matter more than raw size.** With polygons (Sri Lanka, SMART-OM, BDJ) we can crop around lesions and normal tissue to **simulate close-up endoscope framing**. MeMoSA's image-level labels can't be cropped this way. It is still valuable for whole-image pretraining and for its huge normal class, but it ranks below the polygon sets for this camera.
2. **Close-up dental datasets match the framing better.** AlphaDent (macro) and the caries set, plus the gingivitis sets below, look closer to what our probe sees for teeth and gums.
3. **No public dataset of mucosal lesions taken with an intraoral camera or endoscope exists** (as of this search). [BMC Oral Health 2024](https://link.springer.com/article/10.1186/s12903-024-05195-5) built a portable oral endoscope for oral cancer, but its data is not public, and it only reached F1 = 0.58. That shows how hard the domain gap is. **We must collect our own endoscope frames.**
4. **Simulate the camera during training.** Augment with resizing down to 640×480, JPEG quality 30–70, radial vignetting, synthetic specular highlights, colour-temperature jitter, defocus and motion blur, barrel distortion, and random zoom and crop (scale 0.1–0.5 of the original).

Extra close-up teeth and gums datasets found for this camera:

| Dataset | Size | Labels | Notes |
|---|---|---|---|
| Gingivitis captioning (Data in Brief 2024, [link](https://www.sciencedirect.com/science/article/pii/S2352340924009223)) | 1,096 intraoral images | Gingivitis + captions | Public (Mendeley) |
| GingivitisSeg ([arXiv 2611.15184](https://arxiv.org/pdf/2611.15184)) | 961 | Gingivitis segmentation (MGI) | Public benchmark |
| MIO ([Zenodo 21140854](https://zenodo.org/records/21140854)) | 765 | Healthy / gingivitis / periodontitis | Open |
| AIRC-LABDEN ([PMC13224366](https://pmc.ncbi.nlm.nih.gov/articles/PMC13224366/)) | 10,450, 148 patients | Plaque (orthodontic patients) | Check access |

> **Side note on nose:** the repo's nose dataset (NasalPolyp-CT) is CT scans. An RGB endoscope camera can never produce CT images, so that dataset can't train a live model for this device. The nose needs nasal *endoscopy* image datasets instead. The ear otoscopy sets (Chile, Turkey) do match this camera type reasonably well.

## What we currently have

| Dataset | Images | Labels | Problem for live detection |
|---|---|---|---|
| MOD (Kaggle) | ~517 originals, 7 classes (canker sore, cold sore, gingivostomatitis, mouth cancer, oral cancer, lichen planus, thrush). Sometimes distributed with augmented copies (~5k) | Image-level only | Very small. Mixed, partly web-sourced images. If augmented copies are split randomly, the published 99% accuracy figures are inflated. No normal class. **Demote to supplementary.** |
| Sri Lanka (Piyarathne et al., Zenodo 10664056) | 3,000 from 714 patients, phone cameras | Healthy / benign / OPMD / cancer + **COCO polygons** for lesion and oral cavity | Good fit. Keep it. CC BY-NC-ND, access on request with an institutional email. |

## Better / additional datasets found

### A. Oral mucosal lesions (cancer, OPMD, benign): the core task

| Dataset | Size | Capture | Annotations | Access / licence | Verdict |
|---|---|---|---|---|---|
| **MeMoSA** (Sci Data 2026, doi 10.1038/s41597-026-06998-7) | **30,039 images, 6,426 people**, 5 countries (MY, IN, ID, LK, NP) | Phones ≥13 MP, **flash on**, MeMoSA app or default camera. Some taken by patients themselves | Image-level: 122 diagnoses mapped to 6 types. No lesion 20,253 · OPMD 5,076 · benign 3,054 · cancer 619 · normal variant 721 · developmental 314. Biopsy available for 323 | Register at workbench.memosa.my, then request access and sign the DUA. CC BY or CC BY-NC depending on source | **Best new find.** 10× larger than anything else, with a huge no-lesion class and the closest match to a live camera. Use it for the classifier and for pretraining. No boxes |
| **SMART-OM** (Sci Data 2026, doi 10.1038/s41597-026-06954-5) | 2,469 images, 331 subjects, 8 intraoral regions | Android + iOS, clinical setting | Healthy / normal variant / OPMD / cancer. **Region and lesion polygons** (VIA) | See the paper's data availability section | **Add.** Same style as Sri Lanka and has lesion masks, so it is good for training the detector |
| BDJ 2025 dataset (doi 10.1038/s41415-025-9007-6, Zenodo 14571990) | ? | Clinical photos | Normal / low-risk / high-risk, LabelMe JSON | Restricted, request on Zenodo | Optional extra detector data |
| CODE (figshare 30550889) | 5,386 normal + 180 abnormal | Smartphone, India | Normative mucosa features | figshare | Useful as extra **normal** frames to cut false positives |

### B. Teeth and gums (if the device should also flag caries, gingivitis, calculus)

| Dataset | Size | Annotations | Access | Verdict |
|---|---|---|---|---|
| **Caries detection** (Zenodo 14827784, Sci Data doi 10.1038/s41597-025-05647-9) | 6,313 intraoral images | **Bounding boxes in YOLO / COCO / VOC / LabelMe** | Open, CC BY 4.0, 3.1 GB | Ready for YOLO today. One capture device only |
| **AlphaDent** (arXiv 2507.22512, github.com/ZFTurbo/AlphaDent) | 1,320 photos, 295 patients, 9 classes (caries types, abrasion, filling, crown…) | Instance masks, YOLO-seg layout | Open licence | High quality, but DSLR macro with a mirror, so it will look different from our camera |
| Roboflow Universe sets ("oral-diseases", "Detecting Oral Diseaese", OralCure…) | Small, varied | Boxes: caries, gingivitis, ulcer, calculus, discoloration | Mostly CC BY | Only for prototyping. Quality unknown and often scraped. Check for duplicates before use |

## Recommendation (updated for the mini USB endoscope)

**Priority order for the mouth:**

1. **Sri Lanka + SMART-OM (+ BDJ)**: polygons, so we can make close-up crops. These form the core of the lesion detector. Request access now.
2. **MeMoSA**: request access now. Use it to pretrain the backbone on oral photos and as a large source of normal and lesion images (scale-augmented).
3. **Teeth and gums**: the caries Zenodo set (open, YOLO boxes, ready today), AlphaDent, and the gingivitis sets (captioning set, GingivitisSeg, MIO).
4. **MOD**: last. Use only the originals for classes nobody else has, deduped and group-split.

**Pipeline:**
- Stage A, frame quality gate (cheap classifier): blurry / too dark / glare / not mouth → skip. Without it, live predictions flicker on bad frames.
- Stage B, real-time detector (YOLO-seg or similar) on 640×480 frames: lesion vs normal mucosa, plus caries/gingivitis if in scope. Train it on close-up crops plus the endoscope augmentations above, then fine-tune on our own frames.
- Stage C, smoothing over time: only report a finding if it persists across N frames.

**Own data (essential, start now):**
- Record short videos with the actual probe on volunteers: normal mucosa from all regions, teeth, gums, and any visible lesions (ulcers, gingivitis, caries are common and easy to find).
- Then, in clinics with ethics approval: OPMD and cancer cases with clinician (ideally biopsy) labels.
- Extract frames, label boxes in CVAT or Label Studio, and **split by person/video**, never by frame.
- Even 300–1,000 labelled frames from our camera matter more than any public set for live accuracy.

Report per-patient sensitivity and specificity, especially for OPMD/cancer, measured on our own endoscope frames rather than public test sets.

## Sources
- MeMoSA: https://pmc.ncbi.nlm.nih.gov/articles/PMC13284209/ · https://workbench.memosa.my
- SMART-OM: https://www.nature.com/articles/s41597-026-06954-5 · https://www.researchsquare.com/article/rs-7828390/v1
- Sri Lanka: https://zenodo.org/records/10664056 · https://pubmed.ncbi.nlm.nih.gov/39002299/
- BDJ 2025: https://www.nature.com/articles/s41415-025-9007-6 · https://zenodo.org/records/14571990
- CODE: https://figshare.com/articles/dataset/_b_CODE_-_b_i_Comprehensive_Oral_mucosa_Database_with_Explanations_i_/30550889
- Caries: https://zenodo.org/records/14827784
- AlphaDent: https://arxiv.org/abs/2507.22512
- Roboflow: https://universe.roboflow.com/oraldisease/oral-diseases · https://universe.roboflow.com/sample-data-training/detecting-oral-diseaese
- MOD paper: https://link.springer.com/article/10.1007/s11042-023-16776-x

---

## Adding a "Hemorrhage" (bleeding) class (searched 2026-11-29)

**Main result: no public dataset labels oral hemorrhage as such.** In the mouth, bleeding usually appears as one of four things:

- gingival bleeding (gingivitis/periodontitis)
- active bleeding (blood visible after trauma, extraction or biopsy)
- petechiae, ecchymosis or haematoma (bleeding into tissue: low platelets, anticoagulants, trauma)
- blood blisters (angina bullosa haemorrhagica)

Datasets exist only for the first two, and only partly.

| Source | What it has | Size | Labels | Access | Use for us |
|---|---|---|---|---|---|
| **AIRC-LABDEN** (Mendeley [Part 1](https://data.mendeley.com/datasets/g8yhdvgjy2/3) / Part 2 doi 10.17632/xjs4bfgzj5.3) + [Zenodo 23138199](https://zenodo.org/records/23138199) bleeding models | Intraoral photos of orthodontic patients with **probing-based gingival bleeding (Sulcus Bleeding Index) for 28 teeth/patient** | ~10,450 images, 148 patients | Per-tooth bleeding score (clinical, not drawn on the image). Zenodo adds tooth boxes, a crop manifest and 15 trained DINOv2 models | Open, CC BY 4.0 | **Best "gum bleeding" source.** Labels are "bleeds on probing", which is not always visible blood in the photo |
| Gingivitis captioning ([Mendeley 3253gj88rr](https://data.mendeley.com/datasets/3253gj88rr/1)) | Anterior gums. The "severe" grade includes spontaneous bleeding | 1,096 | MGI grade + captions | Open | Gum inflammation and bleeding severity |
| Roboflow: [DentalDiseaseDetection](https://universe.roboflow.com/dental-project-6emos/dentaldiseasedetection) | **BleedingGum** class (+ Decay, Ulcer, …) | small, unverified | Boxes | Check the page | Quick prototype of a box detector |
| Roboflow: [training-bleeding](https://universe.roboflow.com/mbs2/training-bleeding), [bleeding](https://universe.roboflow.com/jnu-xgu0q/bleeding-aqw8s) | "Bleeding" class. Not clearly oral; one lists teeth/bleeding/no-blood counts (~40 bleeding images) | tiny | Boxes | Check | Look at the images before using |
| **WCEBleedGen** ([Zenodo 10156571](https://zenodo.org/records/10156571), [arXiv 2408.12466](https://arxiv.org/abs/2408.12466)) | **Capsule-endoscopy** frames of the GI tract: bleeding vs non-bleeding | 2,618 (1,309 / 1,309) | **Masks + boxes (YOLO / XML)** | Open | Not mouth, but **endoscope + LED + fresh blood on wet mucosa**, close to what our probe sees. Good for pretraining an "active blood" detector |
| Kvasir-Capsule (Simula) | GI capsule endoscopy, has a fresh-blood class | a few hundred blood frames | Image labels (some boxes) | Open | Same idea as WCEBleedGen |
| MeMoSA (30k, on request) | 122 diagnoses. May include vascular or traumatic lesions; the list was not visible | ? | Image-level | Request | Check its diagnosis list after access is granted |
| BDJ / Cairo set ([Zenodo 14571990](https://zenodo.org/records/14571990)) | ~9,201 phone + DSLR oral images, normal / low / high risk | 9,201 | LabelMe | Restricted | No bleeding class |

Nothing public was found for **petechiae, haematoma/ecchymosis or blood blisters**. Only scattered case-report photos exist.

### Recommendation for the hemorrhage class
1. **Define it narrowly first: "visible blood / active bleeding".** It is visually distinctive (bright red, glossy, often with specular glare), so it is realistic for a live detector.
2. **Pretrain on WCEBleedGen** (endoscope blood, boxes and masks), then **fine-tune on oral data**: AIRC-LABDEN crops with SBI ≥ 2, Roboflow BleedingGum, and **our own endoscope frames**. Gingival bleeding after brushing or probing, and post-extraction sites in a dental clinic, are easy to film with the `live_demo.py` recorder.
3. Treat **gingival bleeding** as a separate label from **active haemorrhage**. Later add petechiae/haematoma only if a clinic partner can supply labelled cases.
4. Make it a **detector (boxes)**, not one more class in the 7-class MOD classifier. A frame can show bleeding together with any other disease.

---

## More data for our 6 disease classes (searched 2026-11-30)

**Why:** v4 + cancer boost reaches 75.7% test accuracy, but OLP, Gum and OT are stuck at 56–57% recall. They have only
43–65 training photos each. Training changes (v3, v4) moved the score by only a few points; more photos of the weak
classes is the biggest remaining lever. Our classes: CaS = canker sore (aphthous ulcer), CoS = cold sore (herpes
labialis), Gum = gingivostomatitis, OLP = oral lichen planus, OT = oral thrush (candidiasis), cancer = MC + OC.

| For class | Dataset | Images for that class | Licence / access | Notes / verdict |
|---|---|---|---|---|
| **OLP** (weak) | Rangsit OLP set, [Mendeley n97nsmnrm9](https://data.mendeley.com/datasets/n97nsmnrm9) | 747 OLP + 599 non-OLP clinical photos | CC BY 4.0, open download | **Biggest win if the raw photos are in the zip.** The page lists pre-extracted `.npy` features and code; check the zip. If photos are missing, email the authors (Rangsit University) |
| OLP | Roboflow [lichenplanus](https://universe.roboflow.com/lichenplanus) | ~25 | check page | Tiny; only after deduplication |
| **OT** (weak) | Roboflow [PANGIL DATASETS](https://universe.roboflow.com/kerl-ubv9k/pangil-datasets) | "Oral Candidiasis" class, count not shown | CC BY 4.0, Roboflow login | Only public thrush source found. Also has aphthous ulcer and gingivitis classes. Detection boxes, so crop or use whole images |
| **CaS** | Roboflow [ulcer_detection-12cr0](https://universe.roboflow.com/aadith/ulcer_detection-12cr0) | 382 aphthous ulcers | check page (Roboflow) | Used by OralGPT (arXiv 2510.13911) as recurrent aphthous ulcer images |
| CaS | Kaggle [salmansajid05/oral-diseases](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) | ~265 mouth ulcers (+ caries, calculus, gingivitis, discoloration, hypodontia) | Kaggle login, check licence | Its "Gingivitis" is gum inflammation, **not** gingivostomatitis: do not map it to Gum |
| CaS / CoS | Autooral, [GitHub wurenkai/HF-UNet-and-Autooral-dataset](https://github.com/wurenkai/HF-UNet-and-Autooral-dataset) | 420 ulcer images, 5 types incl. herpes-like and aphthous ulcers, with masks | CC BY-NC (research only) | 256×256 crops. Herpes-like ulcers are intraoral, not lip cold sores; check before mapping to CoS |
| **cancer** | Oral Images Dataset, [Mendeley mhjyrn35p4](https://data.mendeley.com/datasets/mhjyrn35p4/2) | 158 malignant (+165 benign, types not named) | CC BY 4.0, open | Phone + intraoral camera. Use only the malignant folder |
| cancer | Kaggle "Oral cancer (lips and tongue) images" (shivam17299) | ~87 cancer / ~44 non-cancer | Kaggle, check licence | Small, web-scraped, may overlap with MOD |
| cancer, healthy | MeMoSA (see above) | 619 cancer, 20,253 no-lesion | request + DUA | Still the best large source; request access |
| **healthy** (new class) | CODE, [figshare 30550889](https://figshare.com/articles/dataset/_b_CODE_-_b_i_Comprehensive_Oral_mucosa_Database_with_Explanations_i_/30550889) | 5,386 normal smartphone photos | figshare (check licence) | Lets the model say "no disease" instead of always naming one |
| healthy | SMART intraoral, [AIKosh](https://aikosh.indiaai.gov.in/home/datasets/details/smart_intraoral_images_dataset_1.html) | 1,850 (normal / variation / OPMD), 235 patients | licence "NA", ask | Same group as SMART-OM |
| CaS / CoS / Gum | Roboflow ["Augmentation"](https://universe.roboflow.com/research-projects-sbr3f/augmentation-8wqvc) | canker sore, cold sore, gingivostomatitis | CC BY 4.0 | **Probably a re-upload of MOD itself. Do not add** without deduplication: copies of our test photos would leak |

**Gaps:** no public set was found for **gingivostomatitis** or **lip cold sores** beyond MOD. These need clinic partners or
our own endoscope frames. Image libraries such as DermNet are copyrighted and not licensed for training.

### How to add external data safely (so results stay comparable)
1. **Deduplicate against MOD and between sources.** Many of these sets are scraped from the same web images as MOD. Any copy of a
   MOD test photo in training would inflate the score. `make_group_split.py --invariant` already finds flipped/rotated
   near-duplicates; run it over MOD + new data together.
2. **External photos go into training (and the CV folds) only.** The 74 MOD test photos stay the test set, so v6 can be compared
   with v1–v5.
3. **Watch for source shortcuts.** If all OT photos come from one Roboflow set, the model can learn "this camera = thrush".
   Check recall per source, and mix sources within each class where possible.
4. **One change at a time:** v6 = best recipe so far + the new data, nothing else.
5. **Licences:** CC BY and CC BY-NC are fine for research; a commercial device needs CC BY (or permission) for every source.

**How to import (built 2026-11-30):**
1. Download a dataset and unzip it into its own folder under `data\external\`, e.g. `data\external\rangsit_olp\`.
   Roboflow: export as "Folder Structure" (classification) or "YOLOv8" (detection, e.g. PANGIL).
2. Copy `data\external\sources.example.csv` to `data\external\sources.csv` and add one line per folder:
   `folder,class,format`. Example: `rangsit_olp/OLP,OLP,folder` or `roboflow_pangil,OT,yolo:Oral Candidiasis`.
3. Run `run_mouth.bat`. Step 9 runs `scripts\import_external.py`:
   - It drops every external photo that is a copy of any MOD photo (exact, near-duplicate, flipped or rotated).
   - It keeps one photo per near-duplicate group across sources, and drops groups with conflicting labels.
   - YOLO exports are cropped around the chosen class's boxes (close-up, like our endoscope).
   - It writes `data\mouth\mod\split_v2\split.csv`: split v1 unchanged, plus the external photos marked `extra`.
   - The report is `split_v2\import_summary.txt`, with counts per source and class and the MOD copies found.
     **If one source is mostly MOD copies, it is a re-upload: remove it from sources.csv.**
4. Step 10 trains v6 (v5 recipe + `extra` photos). `extra` photos are used for training only (every fold). The CV and test
   photos are exactly split v1's, so v6 is directly comparable with v1–v5.
5. After adding more data, delete `models\mouth_mod_v6_external` to retrain (or make it v7 in a new folder).

New classes (e.g. healthy) are refused for now: without healthy photos in the test set, the test score would be meaningless.

**Next action:** download the open ones (Rangsit OLP zip, Mendeley oral images, Roboflow ulcer and PANGIL exports) into
`data/external/<source>/<class>/`. Then follow "How to import" above.
