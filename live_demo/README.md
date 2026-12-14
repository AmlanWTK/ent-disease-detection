# Live camera demo (research only, not a diagnosis)

Point the USB endoscope (or any webcam) at the mouth, drag a square box over the region of interest, and the page
shows the model's label and probabilities for that box, updating live.

**This is a research demo, not a diagnostic tool.** The models were trained on 501 public web/clinic photographs
(MOD). On an outside set of Sri Lankan phone photos they separated cancer from everything else only moderately well
(AUROC about 0.85). They know only the six MOD categories and have **no "healthy" class**, so a healthy mouth still
gets one of the six labels. The page says this on screen.

## Run it (Windows PC with the GPU)

1. Plug the endoscope into the PC. Close any other program using it (Camera app, OBS, `src\mouth\live_demo.py`).
2. In PowerShell, from the repo root (`E:\ent-disease-detection`):

   ```
   git fetch origin
   git checkout live-demo-browser
   .\live_demo\run_live_demo.bat
   ```

3. The browser opens http://localhost:8000 (if it doesn't, open it yourself in Chrome or Edge). Allow camera access
   when asked. If the laptop webcam appears instead of the endoscope, choose the endoscope in the camera list at the
   top left (the page remembers your choice).
4. Drag the box over the region. Drag its bottom-right corner to resize it. **Whole frame** uses the largest
   centred square. **Space** freezes and resumes the picture.
5. Stop with Ctrl+C in the PowerShell window.

Loading the 10-network v9 ensemble takes about a minute. Your Python must already have torch (CUDA build),
torchvision, transformers and opencv-python (`requirements.txt`). Nothing new to install.

### Options

| Command | What it does |
|---|---|
| `.\live_demo\run_live_demo.bat` | v9 (10 networks, the paper's development model), all networks, flip averaging as trained |
| `.\live_demo\run_live_demo.bat --members 5` | Only the first 5 v9 networks: about 2x faster, less GPU memory |
| `.\live_demo\run_live_demo.bat --model models\mouth_mod_v7_dinov2_base\best.pt` | The v7 5-network ensemble |
| `.\live_demo\run_live_demo.bat --no-model` | Camera and frame-quality check only, no model loaded |
| `--device cpu` | Run on the CPU (slow; use it if the shared GPU is full) |
| `--no-gate` | Classify frames that are dark, blurry or glared too |
| `--blur-min 20` | Accept blurrier frames (the default 40 was set for the endoscope in `src/mouth/live_demo.py`) |
| `--port 8001` | Use another port if 8000 is taken |

The GPU is shared. The demo loads all networks onto the card at once (about 3.5 GB for v9 with 10 networks). If it
reports "out of memory", use `--members 5` or the v7 model. Never stop other people's jobs.

## What the screen shows

- **Label**: the top class, averaged over the last N usable frames (the "smooth" setting, default 5; the average
  resets when you move the box). It shows **Uncertain** when the top probability is below the paper's abstention
  threshold: the lowest confidence at which the model was 90% accurate on its own out-of-fold predictions
  (`oof_predictions.csv` next to `best.pt`). If that file is missing, the threshold is `--min-conf` (0.6).
- **Bars**: the probability of each of the six classes, and p(cancer) for cancer vs everything else.
- **Frame quality**: frames that are too dark, too bright, glared by the LEDs or out of focus are not classified.
  This is the same gate as the endoscope demo.
- **Dashed square**: the part of the box the model actually sees. Like the paper, it resizes the box and takes the
  centre crop (224 of 255 px).

## Same prediction as the paper

The box is cropped from the camera at full resolution and sent as a JPEG (quality 95) to the local server. From
there it is identical to `scripts/external_eval.py`: RGB → Resize(255) → CenterCrop(224) → ImageNet normalisation
→ softmax averaged over the 4 flips (models trained with `--tta`) and over every ensemble network. This was checked
on a test model: the server's probabilities equal `external_eval.predict_model`'s (maximum difference 0.0). The
cancer boost (`cancer_boost.json`) is **not** applied because the paper reports the unboosted model. The only
difference from the paper is the camera's own JPEG step.

## Privacy

The server listens only on this PC (127.0.0.1). Camera frames go from the browser to the local server, stay in
memory, and are never saved or uploaded. Do not add capture or recording to this demo without an ethics decision,
and never commit images, camera captures or model weights.

## Files

- `server.py`: loads the model, serves the page and answers `/predict` (an image of the box → probabilities).
- `index.html`: the page (camera, box, results). No internet needed.
- `run_live_demo.bat`: starts the server from the repo root.

The older OpenCV window demo with recording and the bleeding detector is `src/mouth/live_demo.py`.
