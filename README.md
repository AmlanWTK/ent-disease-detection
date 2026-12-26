# ENT Disease Detection

Deep learning for detecting diseases from images of the **ear**, **nose** and **mouth**.

## Paper: image-copy leakage in oral disease datasets

The `mouth-pipeline` branch holds the code and results of the paper *Image-copy leakage inflates oral disease
classification accuracy: an audit of two public datasets* (submitted to *Computers in Biology and Medicine*; preprint
link to come).

**Findings in brief**

- Every test image in the authors' augmented MOD release has an augmented copy of the same photograph in training.
- DINOv2-base scores 99.6% on the released split and 62.8% when the same files are regrouped by photograph (mean of
  three seeds); four networks with three seeds each lose 33.9-48.6 points.
- Accuracy rises about 3 points for every 10% of test photographs whose copies are added to training.
- Exact-file and hash checks find almost none of the copies; embedding search with keypoint verification finds 98%.
- With copies kept together, single networks reach about 50-60% on MOD and the strongest models about 70-75%.
- On 2,986 independent Sri Lankan photographs, training on the released split did not improve cancer detection
  (AUROC 0.79 vs 0.85), and a random split by photograph scored 8.6 points above a patient-level split; on SMART-OM,
  photographed once per mouth region, the same comparison found no gap.
- A second public dataset, Kaggle "Oral Diseases", leaks the same way: about 97% of randomly split test images have a
  copy in training.

**Using our split.** `release/mod_split_v1c.csv`, the paper's primary split, lists the 501 distinct original photographs
of the Kaggle download with their copy group and split (366 train / 73 val / 62 test). Train on `train`, select on
`val`, report `test` once, and augment only after splitting. `python scripts/verify_release.py` checks the release and
the paper's counts without the images. `release/README.md` describes every file. No images are included; download MOD yourself.

**Reproducing the paper.** `release/REPRODUCE.md` maps every number in the paper to the script that computes it and
the results file it lands in. Most steps run through `python scripts/run_and_push.py --steps <step>` (see the list at
the top of that script). The results are in `results/paper/`.

**Citing.** Cite the paper (reference to come) and the datasets: Rashid et al., *Multimedia Tools and Applications*
2024;83:33903 (MOD), and Piyarathne et al., *Oral Oncology* 2024;156:106946 (Sri Lankan photographs, Zenodo 10664056).

The rest of this README covers the wider project: ear, nose and mouth models and a live endoscope demo.

## Folder structure

```
ent-disease-detection/
├── data/          # datasets (not pushed to GitHub, see data/README.md)
│   ├── ear/
│   ├── nose/
│   └── mouth/
├── scripts/       # utility scripts (dataset inspection, splitting, etc.)
├── notebooks/     # Jupyter notebooks for experiments
├── src/           # training / model code
├── models/        # saved model weights (not pushed)
└── reports/       # generated reports and charts (not pushed)
```

## Setup

```bash
git clone https://github.com/<your-username>/ent-disease-detection.git
cd ent-disease-detection
pip install -r requirements.txt
```

Download the datasets into `data/` (see `data/README.md`).

## Inspect a dataset

```bash
python scripts/inspect_dataset.py data/ear/chile --out reports/ear_chile
```

## Make a leakage-controlled split

The official Chile ear split leaks: 69 test images are exact copies of training
images, and 326 near-duplicate pairs cross train/test. This script pools all images,
removes copies, groups near-duplicates (same patient / video) and splits by group.

```bash
python scripts/make_group_split.py data/ear/chile/Datos --out data/ear/chile/split_v1 --copy
```

Outputs `split.csv` (path, class, group, split), `split_summary.txt` and
`cross_class_pairs.png` (near-duplicates with different labels to check by eye).

## Mouth: MOD dataset → model → live endoscope

Put the Kaggle MOD download in `data\mouth\mod\` (keep its own sub-folders; the
class is taken from each image's parent folder, existing Training/Testing folders are pooled).

**All steps with one command:** `run_mouth.bat` (Windows) or `bash run_mouth.sh` (Linux/macOS).
Steps 1-4 below run in order, and the live demo starts at the end. Edit the settings at the top of the file to change paths, epochs or camera.

**1. Inspect**

```bash
python scripts\inspect_dataset.py data\mouth\mod --out reports\mouth_mod
```

**2. Leakage-controlled split.** MOD ships augmented copies (flips / rotations of the same
photo). `--invariant` groups those copies so they never end up in both train and test.
Check `split_summary.txt`: "Leaking pairs" must be 0, and the number of groups should be close
to the number of original photos (~517). If one group is huge, lower `--threshold`.

```bash
python scripts\make_group_split.py data\mouth\mod --out data\mouth\mod\split_v1 --invariant --crop 0.8
```

**3. Train** (MobileNetV3 by default, fast enough for live video; uses the GPU automatically).
Training adds an "endoscope look" (low resolution, JPEG, vignette, LED glare, blur, lens distortion).

```bash
python src\mouth\train_classifier.py --data data\mouth\mod --split data\mouth\mod\split_v1\split.csv --out models\mouth_mod_v1
```

Results: `models\mouth_mod_v1\test_report.txt`, `confusion_test.png`, `best.pt`, `model.onnx`.

**4. Live endoscope**

```bash
python src\mouth\live_demo.py --list-cameras
python src\mouth\live_demo.py --model models\mouth_mod_v1\best.pt --camera 1
```

Keys: `s` save frame, `r` record video (to `captures\`), `space` freeze, `q` quit. Without
`--model` it only checks frame quality and records, which is how we collect our own endoscope data.

### Merged classes and the bleeding detector

`run_mouth.bat` also does these steps (steps already done are skipped on re-runs):

- **6-class model**: MC and OC are both cancer and were confused with each other, so they are merged:
  `python src\mouth\train_classifier.py ... --out models\mouth_mod_v2_cancer_merged --merge MC,OC=cancer`
- **Bleeding detector (separate YOLO model)**: bleeding can appear together with any disease, so it is
  a detector that draws boxes, not one more class.
  ```bash
  python scripts\prepare_bleeding_data.py --download
  python src\bleeding\train_detector.py --data data\bleeding\yolo\data.yaml --out models\bleeding_v1
  ```
  Data: WCEBleedGen (capsule endoscopy, CC BY 4.0, https://zenodo.org/records/10156571). To add mouth
  bleeding images later (Roboflow export or our own labelled frames), add `--add-yolo <folder> --bleed-classes BleedingGum`
  and retrain starting from `--model models\bleeding_v1\best.pt`.
  `test_report.txt` gives box mAP and frame-level sensitivity/specificity (how often the alarm is right).
  Note: ultralytics/YOLO is AGPL-3.0.
- **Live demo with both**: `python src\mouth\live_demo.py --model models\mouth_mod_v2_cancer_merged\best.pt --bleed-model models\bleeding_v1\best.pt`

### Paper: the augmented MOD release (optional, for the leak experiment)

The published MOD papers used the dataset authors' augmented release (~5,143 images in Training / Validation /
Testing). To include it in the `[paper]` step, download `Teeth_Dataset-20250624T164231Z-1-001.zip` (48 MB) from
[github.com/ITDSIU20094/Classification-of-MOD](https://github.com/ITDSIU20094/Classification-of-MOD) and extract it
to `data\mouth\mod_released\` (an extra `Teeth_Dataset\` folder inside is fine). Research use only: never upload
these images anywhere. `scripts/leak_experiment.py` then traces every released image to its original photo (hash,
then DINOv2 image similarity), audits the release and trains two more runs: its own folders vs regrouped by photo.

Then `scripts/arch_sweep.py` (the `[sweep]` step, ~5 h the first time, `SWEEP=0` skips it) trains four networks
(DINOv2-base, ViT-B/16, ResNet-50, InceptionResNetV2) x 3 seeds on the released folders, the same files regrouped by
photo and our split v1, with one recipe: `results\paper\sweep\sweep_table.md`, figure `fig5_sweep`. It needs
`timm` (in requirements.txt) for InceptionResNetV2.

**External test (Sri Lanka).** `scripts/external_eval.py` (the `[external]` step, inference only, `EXT_TEST=0` skips it)
tests our models on 3,000 phone photos of 714 Sri Lankan patients (Piyarathne et al., Oral Oncology 156:106946, 2024;
Zenodo record 10664056, access on request, CC BY-NC-ND 4.0: never upload or share these images). Put
`Imagewise_Data.csv`, `Annotation.json` and the extracted `Images.zip` in `data\external\zenodo_oral_cancer\`; the
step is skipped while that folder is missing. Photos that are copies of MOD photos are removed first (hash). It reports
cancer-vs-rest AUROC, sensitivity and specificity, and accuracy on the four diseases both sets share (cancer, lichen
planus, candidiasis, aphthous ulcers), on the whole photo and on a crop around the outlined lesion, with 95% intervals
that resample patients. Healthy photos and diseases MOD does not have (e.g. submucous fibrosis) are reported apart:
our models have no "healthy" or "other" class, so they show how often the model would still name a disease.
Output: `results\paper\external\zenodo\external_table.md`.

**Patient leakage on the Sri Lankan photos.** `scripts/zenodo_leak.py` repeats the leak question on a second dataset:
the same 3,000 photos split 70/15/15 at random by photo (a patient's photos on both sides) and by patient, DINOv2-base,
3 seeds, the dataset's own 4 categories (Healthy / Benign / OPMD / OCA), 95% intervals over patients. Output:
`results\paper\zenodo_leak\zenodo_leak_table.md`.

**Unattended run with automatic push.** `.\run_after.bat` (= `python scripts\run_and_push.py`) runs the missing sweep
runs, the external test, the patient-leak replication, the sweep statistics (`scripts/sweep_stats.py`) and the figures
(Figure 6: external AUROC per model). Before each GPU step it waits until the GPU has
5 GB free (shared PC; `$env:MIN_FREE_GB` changes that), saves each step's output to `results\paper\logs\`, and at the
end commits `results\` and pushes it to GitHub (pulling first if GitHub has newer commits). Don't run `git pull` or
run_mouth.bat while it runs.

### Improved models and the model log

`run_mouth.bat` also trains improved versions in new folders, so older models are never overwritten:

- **Disease v3** (`models\mouth_mod_v3_ensemble`): a 5-model ensemble (`--folds 5`), EfficientNet-B0 at 320 px,
  two-stage training (`--freeze-epochs 2`), MixUp/CutMix (`--mix 0.5`) and flip test-time augmentation (`--tta`).
  `test_report.txt` shows what each part adds and gives 95% intervals.
- **Disease v4** (`models\mouth_mod_v4_ensemble`): the v2 recipe as a 5-model ensemble with flip TTA. It keeps only
  the parts of v3 that helped (see docs/MODEL_LOG.md).
- **Disease v5** (`models\mouth_mod_v5_dinov2`): the v4 recipe with a DINOv2-small network (stronger pretrained
  features, needs `transformers`; train it on the GPU).
- **Disease v7** (`models\mouth_mod_v7_dinov2_base`): the v5 recipe with the bigger DINOv2-base network (GPU).
- **Disease v8** (`models\mouth_mod_v8_dinov2_base_336`): v7 at 336 px instead of 224 px (more detail; `--grad-checkpoint` saves GPU memory).
- **Disease v9** (`models\mouth_mod_v9_dinov2_base_x10`): the v7 recipe as a 10-model ensemble (`--folds 5 --repeats 2`:
  the 5-fold training is repeated on reshuffled folds). Live demo on a CPU laptop: `--members 5`.
- **Disease v10** (`models\mouth_mod_v10_rangsit_olp`): the v7 recipe + up to 80 lichen planus photos from the Rangsit
  dataset (https://data.mendeley.com/datasets/n97nsmnrm9, CC BY 4.0), training only. Unzip it into `data\external\rangsit_olp\`,
  copy `data\external\sources_olp.example.csv` to `sources_olp.csv` and put the folder of the lichen planus photos in it.
  Copies of MOD photos are removed; the cap (`OLP_CAP` in `run_mouth.bat`, a random sample) avoids v6's source shortcut.
- **Disease v6** (`models\mouth_mod_v6_external`): the v5 recipe (DINOv2) plus external photos for the weak classes. Put the data in
  `data\external\`, list it in `data\external\sources.csv` (see `sources.example.csv`), and `run_mouth.bat` imports it:
  copies of MOD photos are removed and external photos are used for training only. Details: `docs\mouth_dataset_survey.md`.
- **Cancer boost** (`src\mouth\tune_cancer.py`, no retraining): multiplies the cancer probability by a weight tuned
  (without the test images) to reach 80% cancer recall. Saved in `cancer_boost.json`; the live demo applies it
  automatically (`--cancer-boost 1` turns it off). Before/after: `cancer_boost_report.txt`.
- **Bleeding v2** (`models\bleeding_v2`): 60 more epochs starting from v1. The alarm threshold is tuned on the
  validation split and saved in `alarm.json`; the live demo reads it automatically.
- **Bleeding v4** (`models\bleeding_v4_mouth`): v2 fine-tuned on WCEBleedGen **plus mouth bleeding photos** from Roboflow
  (v3 tried this but imported no bleeding boxes: polygon labels were skipped; fixed in v4).
- **Bleeding v5** (`models\bleeding_v5_mouth640`): v4 at 640 px, mouth bleeding photos shown 5× (`--oversample-bleeding`),
  alarm threshold tuned on mouth photos only (`--tune-source`). Compared with v4 on the same test frames.
  1. Open https://universe.roboflow.com/dental-project-6emos/dentaldiseasedetection, check the licence, then
     *Download Dataset* → format **YOLOv11** (or YOLOv8) → *Download zip to computer*.
  2. Unzip it into `data\external\roboflow_bleedinggum\`, so that `data.yaml` is directly in that folder.
  3. Open `data.yaml`: if the bleeding class is not called `BleedingGum`, change `BLEED_CLASSES` at the top of `run_mouth.bat`
     (comma-separated, not case-sensitive). Other classes in the export (decay, ulcer, ...) are ignored; their photos are
     kept as "no bleeding" examples, which teaches the detector not to alarm on them.
  4. Run `run_mouth.bat`. The WCE frames keep their old train/val/test split (`--keep-split`), so the 369 WCE test frames
     stay comparable with v1/v2. `test_report.txt` shows WCE and mouth test frames separately, next to v2 on the same frames.
- **Results table:** `python scripts\model_results.py --pick` writes `docs\model_results.md` (every model's numbers)
  and picks the best disease and bleeding models for the live demo.
- **docs/VERSION_CHANGES.md:** one table per model family: which version each one was built from, the one change, the
  numbers before → after, and the verdict. Start here to see how we got from v1 to the current models.
- **results/:** after each run, `scripts\archive_results.py` copies every model's result files (test report, metrics, cancer
  boost, alarm, training curves; no weights) to `results\models\<version>\` and writes `results\INDEX.md`. These are small
  text files kept in git: on the remote PC, run `git add results docs\model_results.md`, `git commit -m "Results archive"`,
  `git push` after a run so they are saved.
- **docs/MODEL_LOG.md:** what each model is, when it was trained, why it was changed and whether it improved.
  Add an entry for every new model.

**Using the NVIDIA GPU:** `pip install torch` installs a CPU-only build on Windows. Step 1 of `run_mouth.bat` prints
`GPU: NONE` in that case. Install the CUDA build once (pick the command for your CUDA version at
https://pytorch.org/get-started/locally/), e.g. `pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128`.

Live demo on a slow CPU with an ensemble: add `--members 2` to use only the first 2 models of the ensemble.

MOD has no "healthy" class, so the model always names a disease. Treat live output as a
pipeline test until the model is retrained with our own endoscope frames. See
`docs/mouth_dataset_survey.md` for better datasets.
