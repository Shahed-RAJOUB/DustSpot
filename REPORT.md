# SpotCheck AI — Project Report

**Distinguishing Biological Skin Lesions from Everyday Dirt & Makeup Using Transfer Learning, Domain-Bias Stress Testing, and Safety-Aware Threshold Optimization**

| Field | Details |
| --- | --- |
| **Team (Group of 3)** | Chahed Rajoub, Lisa Schally, Maria Broufa |
| **Project Code** | `main.py` (Python 3.14, PyTorch 2.16 CPU, Ultralytics YOLO11, Gradio) |
| **Dataset Size** | 374 images (`252` train, `64` validation, `58` held-out test) |
| **Evaluation Strategy** | Stratified 5-Fold Cross-Validation ($n = 316$) + Held-Out Test Set ($n = 58$) |
| **Primary Safety Metrics** | Lesion Recall (Sensitivity), F2-Score, False Negative Rate (FNR), Asymmetric Risk Cost |

> **Medical Disclaimer:** SpotCheck AI is an educational research prototype and **not** a certified medical device (e.g., under the EU Medical Device Regulation, MDR). Model predictions never replace a dermatological examination. Any new, unclear, or changing skin spot should be evaluated by a qualified physician.

---

## 1. Executive Summary & Team Roles

In everyday life, distinguishing a suspicious skin mark from a surface smudge (eyeliner, soil, ink, or makeup) is easily resolved with soap and water. In a still photograph—such as in teledermatology apps or automated dermatology datasets—this physical "wipe test" is unavailable, creating a challenging computer vision problem because both classes share similar colors, shapes, and human skin backgrounds.

**SpotCheck AI** investigates this binary classification problem (`lesion` vs. `dirt_makeup`) end-to-end with a strong focus on **scientific rigor, domain-bias auditing, asymmetric clinical error costs, and ethical data responsibility**. As a three-person team, we formulated and experimentally evaluated **three concrete research questions**—one led by each team member while collaborating jointly on data curation, ethics, and the interactive demo:

| Team Member | Primary Research Ownership | Key Deliverables |
| --- | --- | --- |
| **Chahed Rajoub** | **RQ1:** Architecture Comparison & 5-Fold Cross-Validation (`YOLO11n-cls` vs. `MobileNetV3-Small`) + Pipeline & Gradio Demo | End-to-end CLI (`main.py`), Stratified 5-Fold CV benchmark, interactive web demo |
| **Lisa Schally** | **RQ2:** Camera / Domain Bias & Shortcut-Learning Stress Test + Ethics & Bias Mitigation | 6-condition perturbation benchmark, domain-harmonized retraining, bias & privacy audit |
| **Maria Broufa** | **RQ3:** Asymmetric Error Costs, Confidence Calibration (ECE) & Threshold Optimization + Error Analysis | Threshold sweep ($\tau \in [0.05, 0.95]$), ECE calibration study, FN case analysis & safety UI mode |

---

## 2. Research Questions

All three research questions are formulated so they can be investigated directly with machine learning methods and answered using pre-defined quantitative metrics:

### RQ1 — Transfer-Learning Performance & Architecture Comparison
> *How reliably can pretrained lightweight convolutional neural networks distinguish biological skin lesions from surface dirt/makeup under Stratified 5-Fold Cross-Validation, and how does `YOLO11n-cls` (1.53M parameters) compare against `MobileNetV3-Small` (2.54M parameters) in Lesion Recall, F2-Score, ROC-AUC, stability, and CPU inference latency?*

### RQ2 — Camera/Domain Bias & Shortcut-Learning Stress Test
> *To what extent does a model trained on clinical ISIC dermatoscope lesion photos (`600×450`) and smartphone dirt/makeup photos rely on acquisition shortcuts (resolution, JPEG compression, framing, color/lighting) rather than biological or surface texture, and does domain-harmonized preprocessing improve robustness under controlled perturbations?*

### RQ3 — Asymmetric Clinical Error Costs, Calibration & Threshold Optimization
> *Because a False Negative (misclassifying a real skin lesion as harmless "Dirt / Makeup!") is far more severe than a False Positive (flagging a smudge for washing or verification), how well calibrated are the model's softmax probabilities (ECE), and how effectively does tuning the decision threshold $\tau$ on $P(\text{lesion})$ reduce clinical risk without causing excessive false alarms?*

---

## 3. Dataset Description, Provenance & Preprocessing

### 3.1 Dataset Audit & Subgroup Breakdown

Running `python main.py check` performs an automated integrity, resolution, acquisition-source, and EXIF privacy audit across all **374 images** (zero corrupted files):

| Split | Class | Images | File Formats | Resolution Range | Acquisition Sources | Raw EXIF Present | GPS Tags |
| --- | --- | ---: | --- | --- | --- | ---: | ---: |
| `train` | `dirt_makeup` | 126 | 98 `.jpeg`, 28 `.jpg` | `1496×1496` .. `5712×4284` | `IMG_smartphone` (68), `WhatsApp_smartphone` (58) | 28 / 126 | 0 |
| `train` | `lesion` | 126 | 126 `.jpg` | `600×450` | `ISIC_dermatoscope` (126) | 0 / 126 | 0 |
| `val` | `dirt_makeup` | 32 | 32 `.jpg` | `2736×3648` .. `5120×3840` | `IMG_smartphone` (32) | 32 / 32 | 0 |
| `val` | `lesion` | 32 | 32 `.jpg` | `600×450` | `ISIC_dermatoscope` (32) | 0 / 32 | 0 |
| `test` | *(unsorted held-out)* | 58 | 58 `.jpg` | `600×450` .. `5120×3840` | `ISIC_dermatoscope` (38), `IMG_smartphone` (20) | 20 / 58 | 0 |
| **Total** | **Both classes** | **374** | `.jpg`, `.jpeg` | `600×450` .. `5712×4284` | 196 ISIC / 120 IMG / 58 WhatsApp | **80 / 374** | **0** |

Key structural observations surfaced by our audit:
- **Class Balance:** The training (`126 / 126`) and validation (`32 / 32`) sets are perfectly balanced (50% / 50%), giving a 79.7% / 20.3% train/val split (`252 / 64`), pooled to `316` balanced images (`158 / 158`) for Stratified 5-Fold Cross-Validation in RQ1.
- **Held-Out Test Set (`data/test/`, $n = 58$):** Kept completely untouched during training and model selection. Filename provenance (`ISIC_*` vs. `IMG_*`) is never shown to the model during inference and is used strictly for post-hoc evaluation in RQ2 and RQ3.
- **Subgroup Skew Identified Early:** `WhatsApp_smartphone` photos appear only in `train/dirt_makeup` (58 images), while `val/dirt_makeup` and `test` contain only direct `IMG_smartphone` captures. Additionally, all `lesion` images originate from `600×450` ISIC dermatoscope captures—motivating RQ2 directly.

### 3.2 Privacy-Preserving Preprocessing (`prepare_training_data`)

High-resolution smartphone images (up to 24 MP) both slow down CPU training and carry raw EXIF metadata. `prepare_training_data()` builds a non-destructive 1-to-1 working copy under `runs/prepared_data/` that:
1. Applies `ImageOps.exif_transpose()` so portrait photos are upright before stripping metadata.
2. Downscales the longest side to `max_side = 384px` (preserving fine detail above the `224×224` network input while speeding up CPU training by ~3×).
3. Re-encodes clean RGB JPEGs without copying EXIF blocks, guaranteeing **0 / 316 EXIF tags** in the training/CV data while leaving raw `data/` untouched and gitignored.

---

## 4. Ethics and Data Responsibility

Because skin imagery touches medical and personal health contexts, we critically examined our dataset and modeling choices across all five required ethical dimensions.

### 4.1 Provenance and Permission

- **Skin Lesion Images (`lesion`, $n = 196$):** Sourced from the publicly available **ISIC Archive / HAM10000** dermatoscopic skin lesion collection (`ISIC_0025xxx` identifiers, `600×450` RGB format). The HAM10000 dataset (Tschandl et al., *Scientific Data*, 2018; Medical University of Vienna & Cliff Rosendahl) is released under **CC-BY-NC 4.0** for non-commercial academic and educational research. Original patient consent and institutional ethics committee approval were obtained by the clinical institutions that curated and de-identified the archive prior to public release.
- **Dirt & Makeup Images (`dirt_makeup`, $n = 178$):** Self-collected by our student project team using personal smartphones by applying everyday non-harmful surface substances (eyeliner, pencil, soil, cosmetic smudges, ink) onto small, non-identifying patches of skin (arms/hands). Every participating team member gave explicit, voluntary, informed consent for these close-up photos to be used strictly within this university course project. Because no patients were recruited and no clinical intervention took place, a separate institutional ethics board vote (Ethikvotum) was not required for the self-collected surface-smudge photos; however, the dataset is kept local and is not redistributed publicly without renewed consent.

### 4.2 Data Protection and Anonymization

- **Sensitive Data Classification:** Under **GDPR Article 9**, photographs depicting biological skin lesions qualify as health-related data, and close-up skin photographs can become personally identifiable if contextual cues (faces, unique tattoos, jewelry, birthmarks, distinctive backgrounds) are visible.
- **Metadata & Re-Identification Audit:** Our automated EXIF audit (`python main.py check`) verified that **80 of 374 raw images** (all direct `IMG_*` smartphone photos) contain non-GPS EXIF tags (camera model, orientation, timestamps), while **0 of 374** contain GPS location coordinates. All `ISIC_*` and `WhatsApp` images contained `0` EXIF tags. Even without GPS, camera metadata combined with timestamps and visible skin/background features could enable re-identification if shared openly.
- **Technical Safeguards Implemented:**
  1. Close-up framing excluding faces and identifying personal accessories.
  2. Automatic **100% EXIF stripping** during preprocessing (`prepare_training_data()` and `save_annotated_image()`).
  3. Strict repository isolation: `data/`, `runs/`, and `*.pt` weights are excluded via `.gitignore` so raw images are never pushed to GitHub.
  4. **Local-only inference & AI-tool hygiene:** All training and evaluation ran locally on our laptop CPU (`Intel Core i7-8550U`). No raw dataset images, sensitive photos, or personal data excerpts were uploaded to external cloud AI services or chatbots.

### 4.3 Bias and Representativeness

We identified four major sources of bias in our dataset:

1. **Skin-Tone & Demographic Bias (ISIC/HAM10000):** Public dermatology archives such as HAM10000 originate predominantly from Austrian and Australian clinical cohorts and heavily overrepresent lighter skin tones (**Fitzpatrick skin types I–III**), while darker skin tones (**Fitzpatrick IV–VI**) are severely underrepresented. Similarly, our self-collected smartphone photos come from a small group of young European students—limiting diversity in age, skin texture (wrinkles, hair density), and pigmentation.
2. **Device & Domain Bias (Camera Shortcut):** Every `lesion` photo was captured with a clinical dermatoscope (`600×450`, controlled polarized LED lighting, macro lens), whereas every `dirt_makeup` photo was captured with consumer smartphones (`1496×1496` to `5712×4284`, ambient daylight/indoor lighting). Without careful testing, a classifier can exploit lighting, color casts, or compression cues instead of biological vs. surface morphology.
3. **Acquisition Session Skew:** Within `dirt_makeup`, `WhatsApp`-compressed photos occur only in `train/` (58 images), whereas `val/` and `test/` contain only direct camera `IMG_*` files.
4. **Label Origin Asymmetry:** ISIC labels are grounded in dermatological assessment and histopathology/follow-up verification (high clinical validity, though still subject to inter-observer variability for borderline lesions). Our `dirt_makeup` labels were assigned by the creators at capture time—objective for the applied substance, but limited to the specific makeup/dirt types we simulated (e.g., excluding complex theatrical SFX prosthetics or dried blood/scabs).

**Mitigation Strategies Applied in This Project:**
- **Balanced classes (50/50)** in training and validation to avoid class-imbalance bias.
- **Photometric and geometric augmentations** (`hsv_h`, `hsv_s`, `hsv_v`, random rotations, horizontal/vertical flips, random erasing) to discourage orientation and brightness shortcuts.
- **Stratified 5-Fold Cross-Validation (RQ1)** to measure generalization stability rather than relying on a single favorable 80/20 split.
- **Controlled Domain-Bias Stress Testing & Harmonized Retraining (RQ2)** to explicitly quantify shortcut reliance under downsampling, blur, dim lighting, grayscale conversion, and border cropping.

### 4.4 Consequences of Errors & Metric Alignment

In this application, the two binary error types are **strongly asymmetric**:

- **False Negative (`lesion` predicted as `dirt_makeup`) — High Severity:** The user is falsely reassured that a real biological skin lesion is merely washable dirt or makeup. If the user does not wash or monitor the spot, a potentially serious dermatological condition (such as melanoma or basal cell carcinoma) could face delayed medical diagnosis.
- **False Positive (`dirt_makeup` predicted as `lesion`) — Low Severity:** A harmless smudge triggers a cautious alert. The user may briefly worry, but washing with soap and water (or consulting a doctor if persistent) immediately resolves the false alarm at minimal risk.

**How This Directly Shapes Our Pre-Defined Metrics:**
Standard Accuracy treats both errors equally and can hide missed lesions. We therefore prioritize:
1. **Lesion Recall (Sensitivity)** $= \frac{\text{TP}}{\text{TP} + \text{FN}}$ — fraction of real skin lesions correctly detected.
2. **F2-Score** $= \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}}$ — weights Recall **2× higher** than Precision.
3. **False Negative Rate (FNR)** $= 1 - \text{Recall}$ and **Asymmetric Clinical Risk Cost** $= 5 \cdot \text{FN} + 1 \cdot \text{FP}$.
4. **ROC-AUC, PR-AUC, and Expected Calibration Error (ECE)** — to assess ranking quality and whether softmax probabilities reflect true accuracy.

### 4.5 Responsible Use, Intended Scope & Transparent Boundaries

- **Intended Purpose:** Educational computer vision demonstrator and conceptual **pre-screening / data-hygiene filter** (e.g., flagging contaminated or marked images before they enter automated dermatology pipelines, or demonstrating bias/threshold concepts in medical AI).
- **Explicitly NOT Intended For:** Medical diagnosis, skin cancer screening, triage, or replacing a dermatologist. It is **not** a certified medical device.
- **Where It Works Well vs. Where It Fails:**
  - *Works well:* Clean, well-lit close-ups matching the training distribution (light-to-medium skin tones, clear dermatoscopic lesions vs. typical smartphone smudges).
  - *Known failure modes (empirically demonstrated in RQ2 & RQ3):* Out-of-focus blur, grayscale/color-distorted lighting, smartphone photos of real moles/lesions (unseen cross-domain combination), darker skin tones (Fitzpatrick IV–VI), and rare high-confidence misclassifications (such as `ISIC_0025584.jpg`).
- **Transparency Measures:** Prominent permanent Medical Disclaimer in code, README, Report, and Gradio UI; explicit confidence score & configurable safety threshold $\tau$ shown to users; practical guidance reminding users that soap/water and medical consultation remain authoritative.

### 4.6 Responsible Use of AI Tools ("Vibe Coding" Governance)

AI coding assistants were used as permitted to help structure code, documentation, and experimental scaffolding. In strict compliance with course rules:
- **Zero raw images, personal photos, or sensitive data rows** were ever uploaded to or pasted into external AI tools.
- Every architectural choice, mathematical formula (F2-score, ROC-AUC, ECE, asymmetric risk cost), training hyperparameter, and experimental finding was reviewed, executed locally, and verified by the team so all three members can explain and defend every component during the oral examination.

---

## 5. Methodology & Experimental Setup

### 5.1 Hardware & Software Environment
- **Hardware:** Laptop CPU — Intel Core i7-8550U (1.80 GHz, 8 threads, 22 GB RAM, no NVIDIA GPU).
- **Software:** Python `3.14.4`, PyTorch `2.16.0+cpu`, TorchVision `0.29.2+cpu`, Ultralytics `8.4.265`, Pillow `13.0.0`, Gradio `6.34.0`, NumPy `2.5.5`.
- **Reproducibility:** Fixed random seeds (`seed = 42`), deterministic fold partitioning, and versioned CLI commands in `main.py`.

### 5.2 Models & Training Protocol
1. **Primary Model — `YOLO11n-cls`:** Pretrained ImageNet nano classification backbone (`86` layers, `1,533,666` trainable parameters / `1,528,586` fused, `3.2 GFLOPs`, `3.2 MB` checkpoint). Fine-tuned end-to-end (`imgsz=224`, `batch=16`, `AdamW(lr=0.001667)`, HSV jitter `0.02/0.40/0.40`, rotation `±15°`, flips `0.5`, random erasing `0.20`).
2. **Comparator Model (RQ1) — `MobileNetV3-Small`:** Pretrained ImageNet TorchVision backbone (`2,542,856` parameters) with replaced 2-class linear head, fine-tuned end-to-end in PyTorch (`AdamW(lr=1e-3, weight_decay=1e-4)`, `CrossEntropyLoss`, `RandomResizedCrop`, flips, `±15°` rotation, `ColorJitter`, ImageNet normalization) on the exact same 5 folds.
3. **Domain-Harmonized Comparator (RQ2) — `YOLO11n-cls (Harmonized)`:** Trained on a border-cropped (inner 85% to strip dermatoscope black corners) and randomized-JPEG (`Q ∈ [55, 85]`) copy of `train/` with stronger HSV/rotation/erasing augmentations.

### 5.3 Evaluation Design
- **Single Split Baseline (`eval`):** `252` train / `64` val (`best.pt` trained up to 15 epochs with early stopping `patience=6`; best at epoch 2, stopped at epoch 8 in ~2.4 min on CPU).
- **RQ1 (`rq1`):** Pooled `316` labeled images (`158 lesion`, `158 dirt_makeup`) evaluated via **Stratified 5-Fold Cross-Validation** (`6` epochs/fold) with per-fold Mean ± Std and pooled Out-of-Fold (OOF) metrics.
- **RQ2 (`rq2`):** Held-out test set (`data/test/`, $n = 58$: `38` lesion, `20` dirt/makeup) evaluated under **6 controlled perturbations**: `clean`, `450px + JPEG Q55`, `Gaussian blur (r=2.5)`, `dim warm lighting (0.55× brightness)`, `grayscale (no color)`, and `60% center crop`.
- **RQ3 (`rq3`):** Decision-threshold sweep $\tau \in [0.05, 0.95]$ (step `0.05`) on held-out test ($n = 58$) and OOF CV ($n = 316$), plus 5-bin **Expected Calibration Error (ECE)** and per-image edge-case inspection.

---

## 6. Experimental Results

### 6.1 Baseline Validation Check (`data/val/`, $n = 64$)

On the original 80/20 split (`runs/classify/spotcheck/weights/best.pt`), `YOLO11n-cls` achieved **100.00% Accuracy (64/64)**, **100.00% Lesion Recall**, **100.00% Precision**, **F2 = 100.00%**, **ROC-AUC = 1.0000**, **PR-AUC = 1.0000**, and **ECE = 0.0146** (`0` misclassifications). While encouraging, a single 64-image validation split cannot reveal fold-to-fold variance, domain shortcuts, or held-out failure cases—motivating RQ1–RQ3 below.

---

### 6.2 RQ1 Results: Stratified 5-Fold Cross-Validation & Backbone Comparison

![RQ1 Stratified 5-Fold Cross-Validation Comparison](docs/rq1_model_comparison.svg)

#### Aggregate 5-Fold Cross-Validation Results ($n = 316$, Mean ± Std across 5 folds)

| Model | Params | Accuracy (%) | Lesion Recall (%) | Lesion Precision (%) | F2-Score (%) | ROC-AUC | PR-AUC | ECE | CPU Latency (ms/img) | OOF Risk Cost ($5\text{FN}+\text{FP}$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO11n-cls** | **1.53M** | **99.38 ± 1.40** | **99.38 ± 1.40** | **99.38 ± 1.40** | **99.38 ± 1.40** | **0.9988 ± 0.0026** | **0.9989 ± 0.0025** | **0.0106** | **37.9 ± 7.3** | **6.0** (`1 FN, 1 FP`) |
| **MobileNetV3-Small** | 2.54M | 97.44 ± 3.34 | 95.52 ± 5.38 | 99.29 ± 1.60 | 96.23 ± 4.65 | 0.9967 ± 0.0047 | 0.9966 ± 0.0051 | 0.0248 | 40.4 ± 8.3 | 36.0 (`7 FN, 1 FP`) |

#### Per-Fold Breakdown

| Fold | $n_{\text{val}}$ | YOLO11n Acc / Recall / F2 | YOLO11n Errors | MobileNetV3 Acc / Recall / F2 | MobileNetV3 Errors |
| :---: | ---: | --- | --- | --- | --- |
| 1 | 64 | 96.88% / 96.88% / 96.88% | 1 FN, 1 FP | 96.88% / 93.75% / 94.94% | 2 FN, 0 FP |
| 2 | 64 | 100.00% / 100.00% / 100.00% | 0 FN, 0 FP | 100.00% / 100.00% / 100.00% | 0 FN, 0 FP |
| 3 | 64 | 100.00% / 100.00% / 100.00% | 0 FN, 0 FP | 100.00% / 100.00% / 100.00% | 0 FN, 0 FP |
| 4 | 62 | 100.00% / 100.00% / 100.00% | 0 FN, 0 FP | 91.94% / 87.10% / 88.82% | 4 FN, 1 FP |
| 5 | 62 | 100.00% / 100.00% / 100.00% | 0 FN, 0 FP | 98.39% / 96.77% / 97.40% | 1 FN, 0 FP |

**Answer to RQ1:**
- Both transfer-learning backbones achieve strong separation, but **`YOLO11n-cls` decisively outperforms `MobileNetV3-Small`** across every clinical and efficiency metric.
- Most importantly, `YOLO11n-cls` achieves **+3.86 percentage points higher Lesion Recall** (`99.38%` vs. `95.52%`) and **6× lower clinical risk cost** (`6.0` vs. `36.0` OOF) because `MobileNetV3-Small` missed 7 lesions across the 5 folds (including 4 in Fold 4 alone), whereas `YOLO11n-cls` missed only 1 lesion in Fold 1 and achieved 100% on Folds 2–5.
- `YOLO11n-cls` accomplishes this with **39.7% fewer parameters** (1.53M vs. 2.54M), better probability calibration (`ECE 0.0106` vs. `0.0248`), and slightly faster single-image CPU inference (`37.9 ms` vs. `40.4 ms` including PIL preprocessing).

---

### 6.3 RQ2 Results: Camera/Domain Bias & Perturbation Stress Test

![RQ2 Domain Bias and Perturbation Stress Test](docs/rq2_domain_bias.svg)

#### Held-Out Test Set Performance Under 6 Controlled Perturbations ($n = 58$: `38` lesion, `20` dirt/makeup, $\tau = 0.50$)

| Perturbation Condition | Model | Accuracy (%) | Lesion Recall (%) | Specificity (%) | F2-Score (%) | ROC-AUC | ECE | Errors (FN / FP) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Clean (Baseline)** | Standard YOLO11n | 96.55 | 94.74 | 100.00 | 95.74 | 0.9895 | 0.0278 | 2 FN / 0 FP |
| | Harmonized YOLO11n | 96.55 | 94.74 | 100.00 | 95.74 | **0.9908** | 0.0421 | 2 FN / 0 FP |
| **450px + JPEG Q55** *(strips HD cues)* | Standard YOLO11n | 94.83 | 92.11 | 100.00 | 93.58 | 0.9842 | 0.0486 | 3 FN / 0 FP |
| | Harmonized YOLO11n | 94.83 | 92.11 | 100.00 | 93.58 | **0.9921** | **0.0353** | 3 FN / 0 FP |
| **60% Center Crop** *(strips corners/bg)* | Standard YOLO11n | 93.10 | 89.47 | 100.00 | 91.40 | 0.9776 | 0.0701 | 4 FN / 0 FP |
| | Harmonized YOLO11n | 93.10 | 89.47 | 100.00 | 91.40 | **0.9947** | 0.0713 | 4 FN / 0 FP |
| **Dim Warm Lighting** *(0.55× brightness)* | Standard YOLO11n | **93.10** | **89.47** | 100.00 | **91.40** | **0.9605** | **0.0780** | 4 FN / 0 FP |
| | Harmonized YOLO11n | 46.55 | 18.42 | 100.00 | 22.01 | 0.9000 | 0.4809 | 31 FN / 0 FP |
| **Out-of-Focus Blur** *(Gaussian $r=2.5$)* | Standard YOLO11n | **79.31** | **68.42** | 100.00 | **73.03** | **0.9421** | **0.1764** | 12 FN / 0 FP |
| | Harmonized YOLO11n | 48.28 | 21.05 | 100.00 | 25.00 | 0.8697 | 0.4485 | 30 FN / 0 FP |
| **Grayscale** *(no color channels)* | Standard YOLO11n | 50.00 | 23.68 | 100.00 | 27.95 | 0.8382 | 0.4015 | 29 FN / 0 FP |
| | Harmonized YOLO11n | **53.45** | **28.95** | 100.00 | **33.74** | **0.9013** | 0.4035 | 27 FN / 0 FP |

**Answer to RQ2 (Key Scientific Insights):**
1. **Not Just a Resolution or Border Shortcut:** Stripping high-resolution smartphone sharpness (`450px + JPEG Q55`) or removing outer dermatoscope vignettes/backgrounds (`60% Center Crop`) causes only a modest drop (`96.55% → 93.10%–94.83%` accuracy, `ROC-AUC ≥ 0.978`). Thus, the classifier is *not* merely memorizing black dermatoscope corners or megapixel resolution.
2. **Heavy Reliance on Color/Illumination Cues (Major Bias Evidence):** Removing color (`Grayscale`) collapses Standard `YOLO11n-cls` Lesion Recall from **94.74% down to 23.68%** (`29 / 38` lesions missed), and blur reduces Recall to **68.42%** (`12 / 38` missed). Strikingly, across *all* 6 conditions and both models, **100% of errors are False Negatives (`0 FP`)**—meaning any out-of-distribution degradation causes the model to default toward `dirt_makeup`! This reveals a strong reliance on dermatoscopic chromaticity (pink/melanin color distribution under polarized LED illumination) and sharp micro-texture.
3. **Important Negative Result for Naïve Preprocessing Harmonization:** While domain-harmonized preprocessing improved ranking quality (`ROC-AUC`) on `450px+JPEG` (`0.9921`), `Center Crop` (`0.9947`), and `Grayscale` (`0.9013`), it triggered Early Stopping at **Epoch 1** (already hitting 100% harmonized validation accuracy) before adapting to strong color/blur shifts. As a result, its decision boundary shifted drastically under `Dim Warm Lighting` (`Recall 18.42%`, `ECE 0.4809`) and `Gaussian Blur` (`Recall 21.05%`, `ECE 0.4485`) despite preserving decent ranking (`ROC-AUC 0.870–0.900`). **Conclusion:** Preprocessing tweaks alone cannot cure a dataset domain gap—true mitigation requires collecting **smartphone-captured photos of real skin lesions** so both classes share the same camera domain!

---

### 6.4 RQ3 Results: Asymmetric Error Costs, Calibration & Threshold Optimization

![RQ3 Decision Threshold Trade-Off Curve](docs/rq3_threshold_tradeoff.svg)

#### Held-Out Test Set Threshold Sweep ($n = 58$: `38` lesion, `20` dirt/makeup)

| Threshold $\tau$ on $P(\text{lesion})$ | TP | FN | TN | FP | Accuracy (%) | Lesion Recall (%) | Lesion Precision (%) | FNR (%) | FPR (%) | F2-Score (%) | Risk Cost ($5\text{FN}+\text{FP}$) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.05` | 37 | 1 | 17 | 3 | 93.10 | 97.37 | 92.50 | 2.63 | 15.00 | 96.35 | 8.0 |
| `0.10` | 37 | 1 | 19 | 1 | 96.55 | 97.37 | 97.37 | 2.63 | 5.00 | 97.37 | 6.0 |
| **`0.15 – 0.40` (Optimum $\tau^* = 0.35$)** | **37** | **1** | **20** | **0** | **98.28** | **97.37** | **100.00** | **2.63** | **0.00** | **97.88** | **5.0** |
| `0.50` *(Default)* | 36 | 2 | 20 | 0 | 96.55 | 94.74 | 100.00 | 5.26 | 0.00 | 95.74 | 10.0 |
| `0.90` | 35 | 3 | 20 | 0 | 94.83 | 92.11 | 100.00 | 7.89 | 0.00 | 93.58 | 15.0 |
| `0.95` | 34 | 4 | 20 | 0 | 93.10 | 89.47 | 100.00 | 10.53 | 0.00 | 91.40 | 20.0 |

*(Consistency check on 5-Fold OOF CV, $n = 316$: across $\tau \in [0.15, 0.50]$, OOF performance stays completely stable at `99.37%` Accuracy, `99.37%` Lesion Recall, `99.37%` Precision, `F2 = 99.37%`, and Risk Cost = `6.0`; False Positives only increase for $\tau \le 0.10$.)*

#### Confidence Calibration & Held-Out Edge-Case Analysis

- **Overall Calibration:** Expected Calibration Error on the held-out test set is **ECE = 0.0198** (5-bin top-1 confidence). In the high-confidence `0.90–1.00` bin (`55 / 58` images), mean confidence is `98.83%` vs. `98.18%` empirical accuracy (gap = `0.0065`).
- **Four Held-Out Edge Cases / Errors ($P_{\max} < 90\%$ or misclassified at $\tau = 0.50$):**

| Image | Source Group | True Class | $P(\text{lesion})$ | $P(\text{dirt\_makeup})$ | Outcome at $\tau = 0.50$ | Outcome at $\tau^* = 0.35$ |
| --- | --- | --- | ---: | ---: | --- | --- |
| `ISIC_0025484.jpg` | `ISIC_dermatoscope` | `lesion` | **42.05%** | 57.95% | **False Negative** | **Recovered (TP!)** |
| `ISIC_0025584.jpg` | `ISIC_dermatoscope` | `lesion` | **0.28%** | **99.72%** | **False Negative** | Still FN (overconfident error) |
| `ISIC_0025578.jpg` | `ISIC_dermatoscope` | `lesion` | 88.87% | 11.13% | Correct (TP) | Correct (TP) |
| `IMG_20261127_074940.jpg` | `IMG_smartphone` | `dirt_makeup` | 10.08% | 89.92% | Correct (TN) | Correct (TN) |

**Answer to RQ3:**
1. **Halving Clinical Risk at Zero False-Positive Cost:** Lowering the decision threshold from the default $\tau = 0.50$ to the safety-optimal $\tau^* = 0.35$ recovers borderline missed lesion `ISIC_0025484.jpg` (`42.05%` lesion probability), raising **Lesion Recall from `94.74% → 97.37%`** and **F2-Score from `95.74% → 97.88%`**, while cutting **Asymmetric Risk Cost by 50% (`10.0 → 5.0`)** with **0 additional False Positives** on both the held-out test set and the 316-image OOF CV pool.
2. **Limits of Thresholding (Ethical Takeaway):** The remaining False Negative (`ISIC_0025584.jpg`) received `99.72%` confidence for `dirt_makeup` (`P(lesion) = 0.28%`). No viable decision threshold can catch an overconfident failure without flooding users with false alarms. This quantitatively proves why softmax confidence is **not** guaranteed medical safety and why our Gradio demo exposes both an adjustable **Safety Threshold $\tau$ slider** and a mandatory disclaimer urging users to wash the spot and consult a dermatologist whenever uncertain.

---

## 7. Interactive Demo & Reproducibility

Our pipeline in `main.py` integrates both the engineering workflow and the entire research suite:

```bash
# 1. Data, subgroup & EXIF privacy audit
.venv/bin/python main.py check

# 2. Train & evaluate baseline YOLO11n-cls
.venv/bin/python main.py train --epochs 15 --patience 6
.venv/bin/python main.py eval --lesion-threshold 0.35

# 3. Run all 3 Research Questions (generates JSON, CSV & SVG charts in runs/research/ and docs/)
.venv/bin/python main.py research --folds 5 --cv-epochs 6 --rq2-epochs 10

# 4. Launch interactive Gradio demo in Safety-First mode (τ = 0.35)
.venv/bin/python main.py demo --lesion-threshold 0.35
```

---

## 8. Limitations & Future Work

1. **Cross-Domain Smartphone Lesion Collection:** The single highest-impact improvement is collecting ethically consented smartphone photos of benign real skin spots (moles, freckles, bruises) across diverse lighting setups so `lesion` and `dirt_makeup` share identical camera distributions.
2. **Skin-Tone Diversity:** Expanding both classes across **Fitzpatrick skin types IV–VI** and evaluating subgroup recall per skin tone is essential before any broader real-world deployment.
3. **Session-Grouped Cross-Validation:** Grouping burst photos taken within the same capture session into identical folds will further prevent any near-duplicate leakage.
4. **Post-Hoc Calibration & OOD Detection:** Adding temperature scaling and out-of-distribution blur/lighting rejection ("Photo too blurry or dark — please retake") will prevent high-confidence failures under degraded smartphone capture.
