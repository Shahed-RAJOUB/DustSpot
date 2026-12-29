# SpotCheck AI — Skin Lesions vs. Dirt & Makeup (YOLO11)

**SpotCheck AI** is a Python + **Ultralytics YOLO11** (`yolo11n-cls.pt`) computer vision pipeline that classifies close-up photos of spots on skin into two categories:

| Internal Class | Presentation Verdict | Visual Meaning |
| --- | --- | --- |
| `lesion` | **Actual Skin Lesion!** | Biological changes growing *within* the skin (moles/nevi, pigmented spots, redness, bruises, scabs). |
| `dirt_makeup` | **Dirt / Makeup!** | External substances sitting *on top of* the skin (soil, soot, eyeliner, mascara, lipstick, paint, ink, smudges). |

> **Medical Disclaimer:** SpotCheck AI is an educational demonstration project and **not** a medical device. An AI prediction never replaces a professional diagnosis — any unclear, new, or changing skin spot should always be evaluated by a dermatologist.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [How the Code Is Organized (`main.py`)](#how-the-code-is-organized-mainpy)
3. [Dataset & Preprocessing](#dataset--preprocessing)
4. [How YOLO11 Is Used](#how-yolo11-is-used)
5. [How We Ran the Pipeline (Setup & Commands)](#how-we-ran-the-pipeline-setup--commands)
6. [Validation, Confidence & Measured Results](#validation-confidence--measured-results)
7. [Interactive Web Demo (Gradio)](#interactive-web-demo-gradio)
8. [Camera Bias & Future Improvements](#camera-bias--future-improvements)

---

## Project Structure

```text
DustSpot/
├── main.py                                # Full end-to-end SpotCheck AI CLI & Gradio app
├── requirements.txt                       # Python dependencies (ultralytics, gradio, pillow)
├── instructions.md                        # Quick-reference run commands
├── .gitignore                             # Excludes data/, runs/, weights (*.pt), .venv/, .idea/
├── README.md                              # Project documentation (this file)
├── Skin Lesions vs. Dirt & Makeup.pdf     # Project presentation & plan
├── docs/                                  # Screenshots of the interactive Gradio demo
│   ├── demo_home.png
│   ├── demo_upload.png
│   ├── demo_upload_dirt.png
│   ├── demo_pred_dirt_eyeliner.png
│   ├── demo_pred_lesion_brown.png
│   ├── demo_pred_lesion_pink.png
│   ├── demo_results.png
│   └── demo_history_4runs.png
├── data/                                  # Local dataset (gitignored)
│   ├── train/
│   │   ├── dirt_makeup/                   # 126 training images
│   │   └── lesion/                        # 126 training images
│   ├── val/
│   │   ├── dirt_makeup/                   # 32 validation images
│   │   └── lesion/                        # 32 validation images
│   └── test/                              # 58 unsorted blind-test images
└── runs/                                  # Generated artifacts (gitignored)
    ├── prepared_data/                     # Non-destructive <=384px EXIF-corrected training copy
    ├── classify/spotcheck/                # Weights (best.pt, last.pt), results.csv, plots
    └── blind_test/                        # Labeled blind-test images & predictions.csv
```

---

## How the Code Is Organized (`main.py`)

Everything lives in a single, cleanly commented script (`main.py`) structured into 8 sections:

| Section | Functions | Purpose |
| --- | --- | --- |
| **1. Configuration** | Constants (`DATA_DIR`, `VERDICT_MAP`, `VERDICT_COLORS`, `MEDICAL_DISCLAIMER`) | Centralizes paths, default YOLO11 model (`yolo11n-cls.pt`), banner colors, and class-to-verdict mapping. |
| **2. Shared Helpers** | `get_device`, `iter_images`, `save_annotated_image`, `load_yolo_model`, `prepare_training_data` | Auto-selects GPU or CPU, normalizes EXIF orientation, renders colored review banners, and maintains the fast resized training copy. |
| **3. Step 1 — Data Audit** | `check_dataset` | Opens and verifies every image across `train/`, `val/`, and `test/`, checks class balance, split ratio, extensions, and resolution ranges. |
| **4. Step 2 — Training** | `train_model` | Fine-tunes pretrained `yolo11n-cls.pt` with transfer learning, lighting/geometric augmentations, RAM caching, and early stopping. |
| **5. Step 3 — Validation** | `evaluate_model` | Runs Ultralytics validation plus a per-image pass over `data/val/`, prints confusion matrix + Precision/Recall/F1, and saves misclassified samples. |
| **6. Step 4 — Blind Test** | `predict_blind_test` | Predicts every unsorted image in `data/test/`, saves labeled copies to `runs/blind_test/labeled/`, and exports `runs/blind_test/predictions.csv`. |
| **7. Step 5 — Web Demo** | `build_demo_interface`, `launch_demo` | Launches a local Gradio upload app that returns the instant verdict, probability breakdown, next-step guidance, and medical disclaimer. |
| **8. CLI Entrypoint** | `build_arg_parser`, `main` | Exposes subcommands `check`, `train`, `eval`, `predict`, `demo`, and `all` (default when running `python main.py` with no arguments). |

---

## Dataset & Preprocessing

### Dataset Audit Summary

| Split | Class | Images | File Formats | Resolution Range |
| --- | --- | ---: | --- | --- |
| `train` | `dirt_makeup` | 126 | 98 `.jpeg`, 28 `.jpg` | `1496×1496` .. `5712×4284` |
| `train` | `lesion` | 126 | 126 `.jpg` | `600×450` |
| `val` | `dirt_makeup` | 32 | 32 `.jpg` | `2736×3648` .. `5120×3840` |
| `val` | `lesion` | 32 | 32 `.jpg` | `600×450` |
| `test` | *(unsorted blind)* | 58 | 58 `.jpg` | `600×450` .. `5120×3840` |

- **Train / Validation Split:** `252` train / `64` val (**79.7% / 20.3%**), perfectly balanced 50/50 between `dirt_makeup` and `lesion`.
- **Integrity:** All 374 images verified readable with zero corrupted files.

### Fast Non-Destructive Preprocessing (`prepare_training_data`)

Many smartphone photos in `dirt_makeup` are ~24 megapixels (`5712×4284`). Decoding and resizing 24 MP JPEGs on a laptop CPU during every epoch initially took ~45–50 seconds per epoch.

To solve this without touching the original dataset:
- `prepare_training_data()` builds an exact **1-to-1** copy of `data/train` and `data/val` inside `runs/prepared_data/`, preserving the exact counts (**252 train / 64 val**).
- Each image is EXIF-transposed (so portrait smartphone photos are upright) and scaled down to `max_side=384px` — still well above YOLO11's `224×224` input size.
- Destination filenames include the original extension tag (`<stem>__<ext>.jpg`) to prevent collisions between `.jpg` and `.jpeg` files.
- If photos are later added, modified, or deleted in `data/`, stale files and Ultralytics `.cache` files inside `runs/prepared_data/` are automatically cleaned up.
- This reduced CPU training speed from **~50s/epoch → ~14–18s/epoch** and validation from **~10s → ~1.5s** (can be bypassed anytime with `--no-resize`).

---

## How YOLO11 Is Used

SpotCheck AI uses **Ultralytics YOLO11 Image Classification** (`yolo11n-cls.pt`) rather than object detection because each input photo is a close-up of a single skin spot requiring a whole-image binary classification verdict.

### Transfer Learning Architecture

- **Pretrained Backbone:** `yolo11n-cls.pt` (Nano classification variant: **86 layers**, **1,533,666 parameters**, **3.3 GFLOPs**; fused/stripped `best.pt` is only **3.2 MB**).
- **Head Replacement:** Ultralytics automatically replaces the pretrained classifier head with a 2-class output layer (`nc=2`: `dirt_makeup`, `lesion`) and transfers **234 / 236** pretrained weight tensors from ImageNet.
- **Why Transfer Learning:** The backbone already recognizes fine textures, edges, specular highlights, and color gradients from ImageNet; fine-tuning adapts those visual features specifically to distinguish surface artifacts from biological skin lesions.

### Training Hyperparameters & Augmentations

| Setting | Value | Reason |
| --- | --- | --- |
| `model` | `yolo11n-cls.pt` | Lightweight enough for fast CPU training and ~11 ms CPU inference. |
| `imgsz` | `224` | Standard classification resolution balancing pore/edge detail and speed. |
| `epochs` / `patience` | `15` / `6` | Early stopping halts training once validation stops improving. |
| `batch` | `16` | Stable gradient updates on 252 training images (16 iterations/epoch). |
| `optimizer` | `auto` → `AdamW(lr=0.001667, momentum=0.9)` | Automatically tuned by Ultralytics for classification fine-tuning. |
| `cache` | `"ram"` | Keeps resized training images in RAM for fast CPU epochs. |
| `hsv_h / hsv_s / hsv_v` | `0.02 / 0.40 / 0.40` | Random hue/saturation/brightness shifts to reduce camera & lighting shortcuts. |
| `degrees`, `fliplr`, `flipud` | `15.0°`, `0.50`, `0.50` | Makes predictions invariant to photo angle and orientation. |
| `erasing` | `0.20` | Random erasing prevents over-reliance on a single image region. |
| `seed` | `42` | Reproducible training runs. |

---

## How We Ran the Pipeline (Setup & Commands)

### 1. Environment & Dependency Installation

Our laptop runs **Linux + Python 3.14.4** on an **Intel Core i7-8550U CPU (8 threads, 22 GB RAM, no NVIDIA GPU)**. To avoid downloading ~3–4 GB of unused CUDA packages, we installed CPU-only PyTorch first, then the remaining dependencies:

```bash
# 1. Create virtual environment (if not already present)
python3 -m venv .venv

# 2. Install CPU-only PyTorch & TorchVision (skip if using an NVIDIA CUDA GPU)
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Install Ultralytics YOLO11, Gradio, and Pillow
.venv/bin/pip install -r requirements.txt
```

### 2. Running the Full Pipeline

Running `all` executes Steps 1 through 4 in sequence (`check` → `train` → `eval` → `predict`):

```bash
# Full pipeline (also the default when clicking Run in PyCharm)
.venv/bin/python main.py all
```

### 3. Running Individual Stages

```bash
# Step 1: Audit dataset folders, image readability, counts, and resolutions
.venv/bin/python main.py check

# Step 2: Fine-tune YOLO11 (customizable epochs, patience, image size, device)
.venv/bin/python main.py train --epochs 15 --patience 6 --imgsz 224

# Step 3: Evaluate on data/val/ and export any misclassified images
.venv/bin/python main.py eval --weights runs/classify/spotcheck/weights/best.pt

# Step 4: Run blind predictions on unsorted data/test/ (or a single photo)
.venv/bin/python main.py predict --source data/test --output runs/blind_test

# Step 5: Launch the interactive Gradio web demo (default: http://127.0.0.1:7860)
.venv/bin/python main.py demo --weights runs/classify/spotcheck/weights/best.pt
```

Useful optional flags:
- `--device cpu` or `--device 0` — force CPU or GPU (default: `auto`).
- `--no-resize` — train directly on raw unresized images in `data/`.
- `--no-cache` — disable RAM image caching.
- `--share` (with `demo`) — generate a temporary public Gradio share URL.
- `--launch-demo` (with `all`) — automatically open the Gradio app right after blind prediction finishes.

---

## Validation, Confidence & Measured Results

### Training Progression (CPU Run)

Executed on **Intel Core i7-8550U CPU** (`torch 2.16.0+cpu`, `ultralytics 8.4.265`):

| Epoch | Elapsed Time | Train Loss | Val Loss | Val Top-1 Acc |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 20.7 s | 0.5503 | 0.1125 | 98.44% |
| **2 (best)** | **33.0 s** | **0.1403** | **0.0087** | **100.00%** |
| 3 | 54.5 s | 0.1371 | 0.0109 | 100.00% |
| 4 | 70.6 s | 0.1338 | 0.0641 | 98.44% |
| 5 | 90.7 s | 0.0960 | 0.0344 | 98.44% |
| 6 | 110.7 s | 0.1226 | 0.0129 | 100.00% |
| 7 | 123.7 s | 0.1609 | 0.0242 | 98.44% |
| 8 | 145.4 s | 0.0933 | 0.0349 | 98.44% |

- **Early Stopping:** Triggered after epoch 8 (6 epochs with no improvement over epoch 2).
- **Total Training Time:** `0.040 hours` (~2.4 minutes) on CPU.
- **Best Checkpoint Saved:** `runs/classify/spotcheck/weights/best.pt` (3.2 MB).

### Validation Strategy & Metrics (`eval`)

Validation uses two complementary checks on the untouched `data/val/` split (64 images: 32 `dirt_makeup`, 32 `lesion`):

1. **Ultralytics Official Validation (`model.val(split="val")`)**: Evaluates Top-1 accuracy and writes `confusion_matrix.svg`, `confusion_matrix_normalized.svg`, and `results.svg`.
2. **Per-Image EXIF-Corrected Audit (`evaluate_model`)**: Runs `model.predict()` on every original validation image, computes the exact confusion matrix plus per-class **Precision**, **Recall**, and **F1**, and saves any misclassified images with `TRUE` vs. `PRED` banners into `runs/classify/spotcheck/misclassified/` for visual error analysis.

**Measured Validation Results (`best.pt`):**

- **Top-1 Validation Accuracy:** **100.00% (64 / 64)**
- **Inference Speed (CPU):** **~11.3 ms per image**
- **Misclassifications:** `0`

| True \ Predicted | `dirt_makeup` | `lesion` | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dirt_makeup` | **32** | 0 | 100.0% | 100.0% | 100.0% |
| `lesion` | 0 | **32** | 100.0% | 100.0% | 100.0% |

### How Confidence Is Calculated

When YOLO11 classifies an image:
1. The image is EXIF-corrected, converted to RGB, and resized/cropped to `224×224`.
2. The `Classify` head outputs raw logits $z = (z_{\text{dirt\_makeup}}, z_{\text{lesion}})$.
3. Softmax converts those logits into normalized class probabilities summing to 1:

$$P(\text{class } i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

4. In `main.py`, Ultralytics exposes:
   - `result.probs.data` — both probabilities (`prob_lesion` and `prob_dirt_makeup`).
   - `result.probs.top1` — index of the highest-probability class (`argmax`).
   - `result.probs.top1conf` — the **confidence score** for the winning class, displayed as a percentage (e.g., `97.9%`).

> **Important Note on Confidence:** Softmax confidence measures how strongly the model favors one class *relative to the training data distribution* — it is **not** a calibrated medical probability. A borderline score (like `58% / 42%`) clearly signals uncertainty, but even a `99%` prediction can be wrong on out-of-distribution photos.

### Blind Test Results (`predict` on `data/test/`)

The blind test folder contains **58 unsorted images** (`20` smartphone `IMG_*` dirt/makeup photos and `38` `ISIC_*` skin lesion photos). Running `python main.py predict` generated annotated review copies in `runs/blind_test/labeled/` and full per-image probabilities in `runs/blind_test/predictions.csv`:

| Predicted Class | Verdict | Count | Min Conf | Median Conf | Mean Conf | Max Conf |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dirt_makeup` | **Dirt / Makeup!** | 22 | 57.95% | 99.72% | 96.05% | 100.00% |
| `lesion` | **Actual Skin Lesion!** | 36 | 88.87% | 100.00% | 98.87% | 100.00% |

- **20 / 20** smartphone `IMG_*` photos were classified as **Dirt / Makeup!**
- **36 / 38** `ISIC_*` photos were classified as **Actual Skin Lesion!**
- **2 blind-test edge cases** (`ISIC_0025484.jpg` predicted `dirt_makeup` at **58.0%** confidence; `ISIC_0025584.jpg` predicted `dirt_makeup` at **99.7%** confidence) are saved in `runs/blind_test/labeled/` for visual inspection and error analysis.

---

## Interactive Web Demo (Gradio)

The interactive demo (`python main.py demo`) is built with **Gradio** (`build_demo_interface` in `main.py`) and runs locally at `http://127.0.0.1:7860` (and can also be hosted directly on **Hugging Face Spaces**).

### How the Demo Works Under the Hood

1. **Image Upload:** Accepts drag-and-drop files, clipboard paste, or webcam capture as a `PIL.Image`.
2. **Preprocessing:** Applies `ImageOps.exif_transpose()` and converts to `RGB` so smartphone photos match training orientation.
3. **YOLO11 Inference:** Runs `model.predict(source=clean_img, imgsz=224)` using `best.pt`.
4. **Outputs Displayed:**
   - **SpotCheck AI Verdict (`gr.Markdown`):** Headline verdict (`Actual Skin Lesion!` or `Dirt / Makeup!`), confidence percentage, and tailored practical guidance.
   - **Class Probabilities (`gr.Label`):** Normalized softmax probability bars for both classes.
   - **Run History:** Gradio automatically records recent predictions and latency in the browser so you can compare test photos side by side.
   - **Medical Disclaimer:** Permanently shown beneath the interface.

### Demo Walkthrough & Live Screenshots

#### 1. Landing Page
Start the server with `.venv/bin/python main.py demo` and open `http://127.0.0.1:7860`:

![SpotCheck AI Gradio Demo Landing Page](docs/demo_home.png)

#### 2. Uploading Skin Spot Photos
Drag and drop (or upload/paste) any close-up photo — either a suspicious skin spot or a surface smudge — before clicking **Submit**:

![Uploading a Skin Lesion Photo](docs/demo_upload.png)

![Uploading a Surface Makeup/Dirt Mark](docs/demo_upload_dirt.png)

#### 3. Live Prediction Examples

- **Dark Makeup / Eyeliner Smudge on Skin → `Dirt / Makeup!` (99.7% confidence, 354 ms):**

![Prediction: Dirt / Makeup! 99.7%](docs/demo_pred_dirt_eyeliner.png)

- **Pigmented Brown Lesion → `Actual Skin Lesion!` (100.0% confidence, 85 ms):**

![Prediction: Actual Skin Lesion! 100.0%](docs/demo_pred_lesion_brown.png)

- **Red / Vascular Skin Lesion → `Actual Skin Lesion!` (97.9% confidence, 61 ms):**

![Prediction: Actual Skin Lesion! 97.9%](docs/demo_pred_lesion_pink.png)

#### 4. Browser Run History (All 4 Live Test Runs)
Side-by-side comparison of 4 consecutive live demo tests on laptop CPU (inference times between **61 ms** and **354 ms**):

| Run | Sample Type | Verdict | Confidence | Latency |
| ---: | --- | --- | ---: | ---: |
| 1 | Dark eyeliner / pencil smudge | **Dirt / Makeup!** | 99.7% | 354 ms |
| 2 | Pink/red vascular lesion | **Actual Skin Lesion!** | 97.9% | 61 ms |
| 3 | Light makeup / skin smudge | **Dirt / Makeup!** | 95.7% | 353 ms |
| 4 | Brown pigmented lesion | **Actual Skin Lesion!** | 100.0% | 85 ms |

![SpotCheck AI Gradio 4-Run History](docs/demo_history_4runs.png)

---

## Camera Bias & Future Improvements

As highlighted in Slide 6 of `Skin Lesions vs. Dirt & Makeup.pdf`, a key real-world challenge is **camera & background bias**:
- Currently, `lesion` images come from the `ISIC` dermatoscope dataset (`600×450`), while `dirt_makeup` images come from smartphone cameras (`1496×1496` to `5712×4284`).
- Even with strong HSV/color/flip augmentations, the model can partially rely on lighting or lens characteristics unless both classes share everyday smartphone framing.

**Recommended next steps to make the model even stronger:**
1. Add smartphone-taken photos of real moles/freckles/bruises to `data/train/lesion/` and `data/val/lesion/` to match the smartphone `dirt_makeup` domain.
2. Ensure both `IMG_03*.jpeg` and `IMG_20261127_*.jpg` photo sessions are represented proportionally in `val/dirt_makeup/`.
3. Inspect the 2 blind-test edge cases (`ISIC_0025484.jpg`, `ISIC_0025584.jpg`) and test with tricky look-alikes (dark eyeliner, realistic SFX makeup, shadows).
4. Push `best.pt` and the Gradio app to **Hugging Face Spaces** for public browser testing.
