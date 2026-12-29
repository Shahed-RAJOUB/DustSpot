# SpotCheck AI — Skin Lesions vs. Dirt & Makeup (YOLO11 & Research Suite)

**SpotCheck AI** is a Python + **Ultralytics YOLO11** (`yolo11n-cls.pt`) and **PyTorch** (`MobileNetV3-Small`) computer vision pipeline and research suite that classifies close-up photos of spots on skin into two categories:

| Internal Class | Presentation Verdict | Visual Meaning |
| --- | --- | --- |
| `lesion` | **Actual Skin Lesion!** | Biological changes growing *within* the skin (moles/nevi, pigmented spots, redness, bruises, scabs). |
| `dirt_makeup` | **Dirt / Makeup!** | External substances sitting *on top of* the skin (soil, soot, eyeliner, mascara, lipstick, paint, ink, smudges). |

**Team (Group of 3):** Chahed Rajoub, Lisa Schally, Maria Broufa
**Full Submission Documents:** [Project Report (`REPORT.md`)](REPORT.md) · [Final Presentation Slides (`PRESENTATION.md`)](PRESENTATION.md)

> **Medical Disclaimer:** SpotCheck AI is an educational demonstration project and **not** a medical device. An AI prediction never replaces a professional diagnosis — any unclear, new, or changing skin spot should always be evaluated by a dermatologist.

---

## Table of Contents

1. [Research Questions (Group of 3)](#research-questions-group-of-3)
2. [Ethics and Data Responsibility](#ethics-and-data-responsibility)
3. [Project Structure](#project-structure)
4. [How the Code Is Organized (`main.py`)](#how-the-code-is-organized-mainpy)
5. [Dataset, Privacy Audit & Preprocessing](#dataset-privacy-audit--preprocessing)
6. [How YOLO11 & Transfer Learning Are Used](#how-yolo11--transfer-learning-are-used)
7. [How We Ran the Pipeline & Research Suite](#how-we-ran-the-pipeline--research-suite)
8. [Baseline Validation & Research Results (RQ1–RQ3)](#baseline-validation--research-results-rq1rq3)
9. [Interactive Web Demo (Gradio)](#interactive-web-demo-gradio)
10. [Limitations & Future Improvements](#limitations--future-improvements)

---

## Research Questions (Group of 3)

To move beyond a single train/validation split and scientifically evaluate generalization, bias, and clinical error costs, our three-person team formulated and experimentally investigated **three ML research questions**:

| ID | Owner | Research Question | Pre-Defined Primary Metrics |
| --- | --- | --- | --- |
| **RQ1** | Chahed Rajoub | *How reliably can pretrained lightweight CNNs distinguish biological skin lesions from surface dirt/makeup under **Stratified 5-Fold Cross-Validation**, and how does `YOLO11n-cls` (1.53M params) compare against `MobileNetV3-Small` (2.54M params)?* | Lesion Recall (Sensitivity), F2-Score, Accuracy, ROC-AUC, PR-AUC, CPU Latency (Mean ± Std) |
| **RQ2** | Lisa Schally | *To what extent does the model rely on **camera/domain shortcuts** (ISIC `600×450` dermatoscope vs. smartphone photos) rather than visual skin/surface texture, and does domain-harmonized preprocessing improve robustness across 6 controlled perturbations?* | F2-Score, Lesion Recall, ROC-AUC, and ECE across `clean`, `450px+JPEG`, `blur`, `low-light`, `grayscale`, `60% crop` |
| **RQ3** | Maria Broufa | *Because missing a real lesion (**False Negative**) is far more severe than flagging a smudge (**False Positive**), how well calibrated are softmax probabilities (**ECE**), and how effectively does tuning the decision threshold $\tau$ on $P(\text{lesion})$ reduce clinical risk?* | False Negative Rate (FNR), Lesion Recall, Precision, F2-Score, ECE, Asymmetric Risk Cost ($5\cdot\text{FN} + 1\cdot\text{FP}$) |

---

## Ethics and Data Responsibility

Because skin imagery touches health and privacy concerns, we critically evaluated our dataset and modeling workflow across all five ethical pillars (see [REPORT.md](REPORT.md#4-ethics-and-data-responsibility) for the complete academic write-up):

### 1. Provenance and Permission
- **Skin Lesion Images (`lesion`, $n = 196$):** Sourced from the public **ISIC Archive / HAM10000** dermatoscopic dataset (`ISIC_0025xxx`, `600×450` RGB, Tschandl et al., *Scientific Data*, 2018), released under **CC-BY-NC 4.0** for non-commercial academic research. Patient consent and ethics approvals were obtained by the originating clinical institutions prior to de-identified publication.
- **Dirt & Makeup Images (`dirt_makeup`, $n = 178$):** Self-collected by our team members on small, non-identifying patches of skin (hands/arms) with explicit, voluntary **informed consent** restricted strictly to this university course project.

### 2. Data Protection and Anonymization
- **Sensitive Data (GDPR Art. 9):** Skin lesion photographs constitute health-related data, and close-up smartphone images can risk re-identification if faces, tattoos, jewelry, backgrounds, or raw metadata are exposed.
- **Automated EXIF Privacy Audit (`python main.py check`):** We audited all 374 raw images without exposing private tag values: **80 / 374 raw images** (all direct `IMG_*` smartphone captures) contain non-GPS EXIF tags (camera model, orientation, timestamps), while **0 / 374** contain GPS tags (`ISIC_*` and `WhatsApp` files have `0` EXIF tags).
- **Mitigations Implemented:** Close-up framing without identifying personal features; **100% automatic EXIF stripping** in `prepare_training_data()` and `save_annotated_image()`; strict `.gitignore` exclusion of `data/`, `runs/`, and `*.pt` weights; **100% local CPU processing**.

### 3. Bias and Representativeness
- **Skin-Tone & Demographic Bias:** ISIC/HAM10000 (Austrian/Australian clinical cohorts) and our student-collected photos strongly overrepresent lighter skin tones (**Fitzpatrick I–III**), leaving darker skin tones (**Fitzpatrick IV–VI**) and older/diverse age groups underrepresented.
- **Camera / Domain Bias:** `lesion` images are clinical `600×450` polarized dermatoscope captures, while `dirt_makeup` images are smartphone (`IMG_*`) and `WhatsApp`-compressed captures (`WhatsApp` appears only in `train/`).
- **Label Origin Bias:** ISIC labels reflect clinical/histopathological evaluation; `dirt_makeup` labels reflect controlled self-application of everyday cosmetics/soil (excluding complex SFX prosthetics or scabs).
- **Strategies Implemented:** 50/50 class balance, strong HSV/geometric/erasing augmentations, Stratified 5-Fold CV (RQ1), and systematic 6-condition perturbation stress testing & harmonized retraining (RQ2).

### 4. Consequences of Errors & Metric Alignment
- **False Negative (`lesion` → predicted `dirt_makeup`) — Most Severe:** Gives false reassurance that a real biological skin change is merely washable dirt, risking delayed dermatological evaluation.
- **False Positive (`dirt_makeup` → predicted `lesion`) — Low Severity:** Triggers a harmless check resolved immediately by washing with soap/water or consulting a doctor if persistent.
- **Metric Reflection:** Accuracy alone treats both errors equally. We therefore prioritize **Lesion Recall (Sensitivity)**, **F2-Score** (weighting Recall 2× Precision), **False Negative Rate (FNR)**, and an **Asymmetric Clinical Risk Cost** ($5\cdot\text{FN} + 1\cdot\text{FP}$), optimized via threshold tuning in RQ3.

### 5. Responsible Use & AI-Tool ("Vibe Coding") Governance
- **Intended Purpose:** Educational research prototype and conceptual image-quality pre-filter (flagging contaminated/marked photos before clinical pipelines).
- **Strictly NOT Intended For:** Medical diagnosis, skin cancer screening, or replacing a dermatologist (not a certified EU MDR medical device).
- **Transparent Boundaries:** Small dataset ($n=374$), limited skin-tone diversity, sensitivity to blur and color loss (proven in RQ2), and non-zero risk of high-confidence failures (proven in RQ3 with `ISIC_0025584.jpg`).
- **AI-Tool Compliance:** AI coding tools were used solely for code structure, evaluation scaffolding, and documentation. **Zero raw images, personal photos, or sensitive data excerpts** were uploaded to external AI tools, and every team member can explain and defend all code, metrics, and results.

---

## Project Structure

```text
DustSpot/
├── main.py                                # Full CLI pipeline, Gradio demo & RQ1-RQ3 research suite
├── REPORT.md                              # Written academic project report (RQs, Ethics, Methods, Results)
├── PRESENTATION.md                        # Slide-by-slide final presentation deck with speaker notes
├── README.md                              # Project documentation (this file)
├── requirements.txt                       # Python dependencies (ultralytics, gradio, pillow)
├── instructions.md                        # Quick-reference run commands
├── .gitignore                             # Excludes data/, runs/, weights (*.pt), .venv/, .idea/
├── Skin Lesions vs. Dirt & Makeup.pdf     # Initial project concept pitch deck
├── docs/                                  # Demo screenshots & exported research SVG plots
│   ├── rq1_model_comparison.svg           # RQ1: 5-Fold CV YOLO11n-cls vs. MobileNetV3-Small
│   ├── rq2_domain_bias.svg                # RQ2: 6-condition perturbation stress test
│   ├── rq3_threshold_tradeoff.svg         # RQ3: Recall/Precision/F2/FNR/FPR threshold curves
│   ├── demo_home.png                      # Gradio landing page with Safety Threshold τ slider
│   ├── demo_pred_dirt.png                 # Live prediction: Dirt / Makeup! (99.7%, τ = 0.30)
│   ├── demo_pred_lesion.png               # Live prediction: Actual Skin Lesion! (98.2%, τ = 0.10)
│   └── demo_history.png                   # Browser run history comparing live predictions
├── data/                                  # Local dataset (gitignored)
│   ├── train/ (dirt_makeup: 126, lesion: 126)
│   ├── val/   (dirt_makeup: 32,  lesion: 32)
│   └── test/  (58 unsorted held-out images: 38 ISIC, 20 IMG)
└── runs/                                  # Generated artifacts (gitignored)
    ├── prepared_data/                     # EXIF-stripped <=384px training copy
    ├── classify/spotcheck/                # Standard YOLO11n-cls weights & plots
    ├── classify/spotcheck_harmonized/     # Domain-harmonized YOLO11n-cls weights
    ├── blind_test/                        # Labeled held-out test images & predictions.csv
    └── research/                          # RQ1-RQ3 JSON, CSV, OOF predictions & SVG charts
```

---

## How the Code Is Organized (`main.py`)

Everything lives in a single, cleanly commented script ([main.py](main.py)) structured into 12 sections (zero `sklearn`/`matplotlib` dependencies required):

| Section | Functions | Purpose |
| --- | --- | --- |
| **1. Configuration** | Constants (`DATA_DIR`, `VERDICT_MAP`, `FN_RISK_WEIGHT`, `MEDICAL_DISCLAIMER`) | Centralizes paths, class verdicts, clinical risk weights ($5\times\text{FN}$), and disclaimer. |
| **2. Helpers & Metrics Engine** | `compute_binary_metrics`, `compute_roc_auc`, `compute_pr_auc`, `compute_ece`, `prepare_training_data` | Pure-NumPy clinical metrics (Recall, F2, ROC-AUC, PR-AUC, ECE) + EXIF-stripping preprocessing. |
| **3. SVG Plotters** | `save_grouped_bar_svg`, `save_threshold_curve_svg` | Generates publication-ready vector charts for RQ1, RQ2, and RQ3 with zero external plotting deps. |
| **4. Step 1 — Audit** | `check_dataset` | Checks readability, class balance, resolution, acquisition subgroups (`ISIC`/`IMG`/`WhatsApp`), and EXIF/GPS privacy counts. |
| **5. Step 2 — Train** | `train_model` | Fine-tunes pretrained `yolo11n-cls.pt` with transfer learning, HSV/geometric augmentations, RAM caching, and early stopping. |
| **6. Step 3 — Eval** | `evaluate_model` | Evaluates on `data/val/` with confusion matrix, Recall, F2, ROC-AUC, PR-AUC, ECE, and saves misclassified samples. |
| **7. Step 4 — Blind Test** | `predict_blind_test` | Predicts `data/test/` using a configurable `--lesion-threshold`, saving labeled images and `predictions.csv`. |
| **8. Step 5 — Web Demo** | `build_demo_interface`, `launch_demo` | Interactive Gradio UI with live **Safety Threshold $\tau$ slider**, probability bars, and medical disclaimer. |
| **9. Research RQ1** | `run_rq1_cv_comparison` | Runs Stratified 5-Fold CV ($n=316$) comparing `YOLO11n-cls` vs. `MobileNetV3-Small` + CPU latency. |
| **10. Research RQ2** | `run_rq2_bias_stress_test` | Trains domain-harmonized `YOLO11n-cls` and stress-tests standard vs. harmonized models across 6 perturbations. |
| **11. Research RQ3** | `run_rq3_threshold_calibration` | Sweeps $\tau \in [0.05, 0.95]$, computes ECE calibration & asymmetric clinical risk, and logs edge cases. |
| **12. CLI Entrypoint** | `build_arg_parser`, `main` | Exposes `check`, `train`, `eval`, `predict`, `demo`, `rq1`, `rq2`, `rq3`, `research`, and `all`. |

---

## Dataset, Privacy Audit & Preprocessing

### Dataset Audit Summary (`python main.py check`)

| Split | Class | Images | File Formats | Resolution Range | Acquisition Sources | Raw EXIF (GPS) |
| --- | --- | ---: | --- | --- | --- | ---: |
| `train` | `dirt_makeup` | 126 | 98 `.jpeg`, 28 `.jpg` | `1496×1496` .. `5712×4284` | `IMG` (68), `WhatsApp` (58) | 28 / 126 (0 GPS) |
| `train` | `lesion` | 126 | 126 `.jpg` | `600×450` | `ISIC` (126) | 0 / 126 (0 GPS) |
| `val` | `dirt_makeup` | 32 | 32 `.jpg` | `2736×3648` .. `5120×3840` | `IMG` (32) | 32 / 32 (0 GPS) |
| `val` | `lesion` | 32 | 32 `.jpg` | `600×450` | `ISIC` (32) | 0 / 32 (0 GPS) |
| `test` | *(held-out blind)* | 58 | 58 `.jpg` | `600×450` .. `5120×3840` | `ISIC` (38), `IMG` (20) | 20 / 58 (0 GPS) |

- **Train / Validation Split:** `252` train / `64` val (**79.7% / 20.3%**), balanced 50/50 (`316` pooled images for 5-Fold CV).
- **Integrity & Privacy:** All 374 images verified readable (`0` corrupted). `prepare_training_data()` creates an EXIF-oriented, `≤ 384px` working copy in `runs/prepared_data/` with **100% of EXIF metadata stripped**, speeding up CPU training by ~3× (`~50s/epoch → ~14–18s/epoch`).

---

## How YOLO11 & Transfer Learning Are Used

- **Primary Backbone — `yolo11n-cls.pt`:** Nano classification CNN (**86 layers**, **1,533,666 trainable parameters** / 1,528,586 fused, **3.2 GFLOPs**, **3.2 MB** `best.pt`), transferring 234/236 ImageNet weight tensors into a 2-class classifier head.
- **Comparator Backbone (RQ1) — `MobileNetV3-Small`:** Pretrained TorchVision ImageNet model (**2,542,856 parameters**) with replaced 2-class linear head, trained with `AdamW(lr=1e-3)`, `CrossEntropyLoss`, and matching geometric/color augmentations on the identical 5 folds.
- **Core Augmentations:** `hsv_h=0.02`, `hsv_s=0.40`, `hsv_v=0.40`, `degrees=15.0`, `fliplr=0.50`, `flipud=0.50`, `erasing=0.20`, fixed `seed=42`.

---

## How We Ran the Pipeline & Research Suite

### 1. Environment Setup (CPU Laptop: Linux, Python 3.14.4, Intel Core i7-8550U)

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

### 2. Core Pipeline Commands

```bash
# Run Steps 1-4 in sequence (check -> train -> eval -> predict)
.venv/bin/python main.py all

# Or individual stages:
.venv/bin/python main.py check
.venv/bin/python main.py train --epochs 15 --patience 6 --imgsz 224
.venv/bin/python main.py eval --weights runs/classify/spotcheck/weights/best.pt --lesion-threshold 0.35
.venv/bin/python main.py predict --source data/test --lesion-threshold 0.35

# Launch Gradio web demo in Safety-First mode (http://127.0.0.1:7860)
.venv/bin/python main.py demo --lesion-threshold 0.35
```

### 3. Research Suite Commands (RQ1, RQ2, RQ3)

```bash
# Run all 3 research questions and export SVG charts to docs/
.venv/bin/python main.py research --folds 5 --cv-epochs 6 --rq2-epochs 10

# Or run each research question individually:
.venv/bin/python main.py rq1 --folds 5 --epochs 6
.venv/bin/python main.py rq2 --epochs 10
.venv/bin/python main.py rq3
```

---

## Baseline Validation & Research Results (RQ1–RQ3)

### Baseline 80/20 Validation (`data/val/`, $n = 64$)

Trained in ~2.4 minutes on CPU (best checkpoint at Epoch 2, early stopping at Epoch 8):
- **Accuracy:** `100.00% (64/64)` · **Lesion Recall:** `100.00%` · **Precision:** `100.00%` · **F2-Score:** `100.00%` · **ROC-AUC:** `1.0000` · **ECE:** `0.0146` (`0` misclassifications).

### RQ1: Stratified 5-Fold Cross-Validation & Backbone Comparison ($n = 316$)

![RQ1 Stratified 5-Fold Cross-Validation](docs/rq1_model_comparison.svg)

| Model | Params | Accuracy (%) | Lesion Recall (%) | Lesion Precision (%) | F2-Score (%) | ROC-AUC | ECE | CPU Latency | OOF Risk Cost ($5\text{FN}+\text{FP}$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO11n-cls** | **1.53M** | **99.38 ± 1.40** | **99.38 ± 1.40** | **99.38 ± 1.40** | **99.38 ± 1.40** | **0.9988** | **0.0106** | **37.9 ms** | **6.0** (`1 FN, 1 FP`) |
| MobileNetV3-Small | 2.54M | 97.44 ± 3.34 | 95.52 ± 5.38 | 99.29 ± 1.60 | 96.23 ± 4.65 | 0.9967 | 0.0248 | 40.4 ms | 36.0 (`7 FN, 1 FP`) |

**Key Finding:** `YOLO11n-cls` outperforms `MobileNetV3-Small` by **+3.86 pp in Lesion Recall** and cuts clinical risk cost by **6×** while using **39.7% fewer parameters**.

### RQ2: Camera/Domain Bias & Perturbation Stress Test (Held-Out Test, $n = 58$)

![RQ2 Domain Bias Stress Test](docs/rq2_domain_bias.svg)

| Condition | Std YOLO11n Acc / Recall / F2 | Harm. YOLO11n Acc / Recall / F2 | Std / Harm ROC-AUC | Errors (Std / Harm) |
| --- | --- | --- | --- | --- |
| **Clean (Baseline)** | 96.6% / 94.7% / 95.7% | 96.6% / 94.7% / 95.7% | 0.990 / **0.991** | 2 FN / 2 FN (`0 FP`) |
| **450px + JPEG Q55** | 94.8% / 92.1% / 93.6% | 94.8% / 92.1% / 93.6% | 0.984 / **0.992** | 3 FN / 3 FN (`0 FP`) |
| **60% Center Crop** | 93.1% / 89.5% / 91.4% | 93.1% / 89.5% / 91.4% | 0.978 / **0.995** | 4 FN / 4 FN (`0 FP`) |
| **Dim Warm Lighting** | **93.1% / 89.5% / 91.4%** | 46.6% / 18.4% / 22.0% | **0.961** / 0.900 | 4 FN / 31 FN (`0 FP`) |
| **Out-of-Focus Blur ($r=2.5$)** | **79.3% / 68.4% / 73.0%** | 48.3% / 21.1% / 25.0% | **0.942** / 0.870 | 12 FN / 30 FN (`0 FP`) |
| **Grayscale (No Color)** | 50.0% / 23.7% / 28.0% | **53.4% / 28.9% / 33.7%** | 0.838 / **0.901** | 29 FN / 27 FN (`0 FP`) |

**Key Finding:** The model is robust to resolution downsampling and tight center cropping (not merely learning dermatoscope corners), but **strongly relies on color/illumination signatures** (grayscale collapses Lesion Recall to `23.7%`, with 100% of errors across all stress tests being False Negatives). Naïve preprocessing harmonization improved ranking (`ROC-AUC`) on cropped/compressed/grayscale inputs, but triggered early stopping at Epoch 1 and became miscalibrated under blur/dim lighting—confirming that **collecting real smartphone lesion photos** is essential to truly close the domain gap.

### RQ3: Asymmetric Error Costs, Calibration (ECE) & Threshold Optimization ($n = 58$)

![RQ3 Decision Threshold Trade-Off](docs/rq3_threshold_tradeoff.svg)

| Setting | Lesion Recall | Lesion Precision | F2-Score | FN / FP | Risk Cost ($5\text{FN}+\text{FP}$) |
| --- | ---: | ---: | ---: | :---: | ---: |
| **Default ($\tau = 0.50$)** | 94.74% | 100.00% | 95.74% | `2 / 0` | `10.0` |
| **Optimal Safety ($\tau^* = 0.35$)** | **97.37%** | **100.00%** | **97.88%** | **`1 / 0`** | **`5.0` (-50%)** |
| Aggressive ($\tau = 0.05$) | 97.37% | 92.50% | 96.35% | `1 / 3` | `8.0` |

- **Calibration:** Overall held-out **ECE = 0.0198** (`98.83%` mean confidence vs. `98.18%` accuracy in the `0.90–1.00` bin).
- **Edge-Case Insight:** Lowering $\tau$ to `0.35` recovers borderline missed lesion `ISIC_0025484.jpg` ($P(\text{lesion}) = 42.05\%$) with **zero False Positives** (also `0` extra FPs across the 316-image 5-Fold OOF pool). However, `ISIC_0025584.jpg` ($P(\text{lesion}) = 0.28\%$) remains an overconfident False Negative—demonstrating why softmax confidence is never a guarantee of medical safety.

---

## Interactive Web Demo (Gradio)

The interactive demo (`python main.py demo --lesion-threshold 0.35`) runs locally at `http://127.0.0.1:7860` and directly integrates RQ3 via a live **Lesion Safety Threshold $\tau$ slider** alongside probability bars, wipe-test guidance, and the permanent Medical Disclaimer.

### Live Demo Screenshots

#### 1. Landing Page with Safety Threshold $\tau$ Control
![SpotCheck AI Gradio Demo Landing Page](docs/demo_home.png)

#### 2. Live Predictions (`Dirt / Makeup!` vs. `Actual Skin Lesion!`)

| Dark Makeup / Smudge (`Dirt / Makeup!` 99.7%, $\tau = 0.30$) | Pigmented Skin Lesion (`Actual Skin Lesion!` 98.2%, $\tau = 0.10$) |
| --- | --- |
| ![Prediction: Dirt / Makeup! 99.7%](docs/demo_pred_dirt.png) | ![Prediction: Actual Skin Lesion! 98.2%](docs/demo_pred_lesion.png) |

#### 3. Browser Run History (21 ms – 332 ms CPU Latency)
![SpotCheck AI Gradio Run History](docs/demo_history.png)

---

## Limitations & Future Improvements

1. **Cross-Domain Smartphone Lesion Photos:** Collect ethically consented smartphone photos of real moles/freckles/bruises across varied lighting to match the smartphone `dirt_makeup` domain.
2. **Skin-Tone Diversity (Fitzpatrick IV–VI):** Expand both classes across darker skin tones and report subgroup recall per Fitzpatrick type.
3. **Session-Grouped CV & Quality Gating:** Group burst captures by photo session during CV and add pre-inference blur/darkness quality warnings in the Gradio app.
4. **Deployment:** Publish `best.pt` and the Safety-First Gradio app to **Hugging Face Spaces** with an accompanying Model Card.
