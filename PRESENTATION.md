---
marp: true
theme: default
paginate: true
title: "SpotCheck AI — Final Project Presentation"
---

# SpotCheck AI
### Skin Lesions vs. Everyday Dirt & Makeup Using Transfer Learning, Bias Auditing & Safety-Aware Thresholding

**Team Members:** Chahed Rajoub · Lisa Schally · Maria Broufa
**Stack:** Python · Ultralytics YOLO11 · PyTorch (MobileNetV3) · Gradio

> *Medical Disclaimer: Educational research prototype — NOT a medical device.*

<!--
Speaker Notes (Chahed — 0:45):
- Welcome everyone. Our project is SpotCheck AI: teaching computer vision to tell real biological skin lesions apart from everyday dirt, makeup, eyeliner, or ink smudges.
- In real life, soap and water settles the question immediately—in a photo, that wipe test is gone.
- Today we present our three research questions, our ethical & data responsibility audit, our real experimental findings, and our live demo.
-->

---

## 1. The Challenge & Real-World Motivation

Why is distinguishing **skin lesions** from **dirt & makeup** hard for AI?

| Challenge | Real-World Impact |
| --- | --- |
| **Same Colors** | Brown, black, red, and violet occur in both moles/bruises and eyeliner/soil/ink |
| **Same Shapes** | Irregular borders appear in both biological pigmentation and smudges |
| **Same Background** | Both sit on human skin with pores, hairs, creases, and shadows |
| **No Physical Wipe Test** | A still image gives zero physical feedback |

**Why it matters:** Filtering false alarms in teledermatology pipelines and flagging contaminated images before they enter medical AI datasets.

<!--
Speaker Notes (Chahed — 0:45):
- Both classes share almost identical color histograms and backgrounds.
- Beyond a fun everyday story, automated pre-checks for contaminated or ink-marked images are a real data-hygiene problem in clinical dermatology pipelines.
-->

---

## 2. Three Research Questions (3-Person Group)

Each team member led one ML-investigable research question tied to pre-defined metrics:

1. **RQ1 — Backbone Comparison & 5-Fold CV** *(Chahed Rajoub)*
   *How reliably does `YOLO11n-cls` (1.53M params) distinguish lesions from dirt/makeup under Stratified 5-Fold CV compared to `MobileNetV3-Small` (2.54M params)?*
2. **RQ2 — Camera/Domain Bias & Perturbation Stress Test** *(Lisa Schally)*
   *Does the model rely on camera/resolution/color shortcuts (ISIC dermatoscope vs. smartphone), and does domain-harmonized preprocessing improve robustness?*
3. **RQ3 — Asymmetric Error Costs & Safety Threshold Tuning** *(Maria Broufa)*
   *How well calibrated is the model (ECE), and how can tuning the decision threshold $\tau$ on $P(\text{lesion})$ minimize critical False Negatives without excessive false alarms?*

<!--
Speaker Notes (Chahed — 0:45):
- Rather than stopping at a single 80/20 split, we structured our project around three rigorous research questions matching our three-person team.
-->

---

## 3. Dataset Audit & Preprocessing (`python main.py check`)

**374 verified images** (0 corrupted), perfectly balanced in training and validation:

| Split | `dirt_makeup` | `lesion` | Acquisition Sources | Resolution | Raw EXIF (GPS) |
| --- | ---: | ---: | --- | --- | --- |
| `train` | 126 | 126 | `ISIC` (126), `IMG` (68), `WhatsApp` (58) | `600×450` – `5712×4284` | 28 / 252 (0 GPS) |
| `val` | 32 | 32 | `ISIC` (32), `IMG` (32) | `600×450` – `5120×3840` | 32 / 64 (0 GPS) |
| `test` *(held-out)* | 20 | 38 | `ISIC` (38), `IMG` (20) | `600×450` – `5120×3840` | 20 / 58 (0 GPS) |

**Non-destructive preprocessing (`prepare_training_data`):**
- EXIF orientation fix (`exif_transpose`) + resize to `≤ 384px` (~3× faster CPU training)
- **100% EXIF metadata stripped** via clean RGB JPEG re-encoding (`0 / 316` EXIF tags in training copy)

<!--
Speaker Notes (Chahed — 0:50):
- Notice how our automated dataset audit immediately flags two crucial facts:
  1. Privacy: 80 of 374 raw files contain non-GPS EXIF metadata (camera/timestamps), which our preprocessing strips 100%.
  2. Bias: All lesion images are 600x450 ISIC dermatoscope photos, while dirt/makeup images come from smartphones and WhatsApp—directly motivating RQ2.
-->

---

## 4. Ethics & Data Responsibility (Part 1: Provenance & Privacy)

1. **Provenance & Permission:**
   - `lesion` ($n=196$): Open **ISIC Archive / HAM10000** (`CC-BY-NC 4.0`, ethically vetted & de-identified clinical data).
   - `dirt_makeup` ($n=178$): Self-captured close-ups by team members with explicit, voluntary **informed consent** for this educational project.
2. **Data Protection & Anonymization (GDPR Art. 9):**
   - Skin lesion photos are sensitive health data; close-ups exclude faces, tattoos, and jewelry.
   - EXIF audit: `80/374` raw files have camera/time EXIF (`0` GPS); preprocessing strips 100% of EXIF.
   - `data/` and `runs/` are `.gitignore`d and processed **strictly locally** on CPU.
3. **AI Tool Governance ("Vibe Coding"):**
   - Zero raw images or personal data were uploaded to external AI tools.
   - Every line of code, metric, and experiment is understood and defensible by all team members.

<!--
Speaker Notes (Lisa — 1:00):
- Handing over to Lisa for Ethics & RQ2.
- We verified provenance and licenses for both sources, audited EXIF metadata programmatically, and kept all personal images strictly local without uploading any dataset photos to external AI chatbots.
-->

---

## 5. Ethics & Data Responsibility (Part 2: Bias, Errors & Limits)

3. **Bias & Representativeness:**
   - **Skin-tone skew:** ISIC/HAM10000 and our student photos overrepresent light skin tones (Fitzpatrick I–III); darker skin tones (IV–VI) are underrepresented.
   - **Camera domain gap:** Dermatoscope (`600×450`) vs. smartphone photos (`IMG` & `WhatsApp`).
   - **Mitigations:** 50/50 class balance, HSV/geometric augmentations, 5-Fold CV, and RQ2 stress testing.
4. **Asymmetric Consequences of Errors:**
   - **False Negative (missed lesion → "dirt/makeup"):** **Severe** — risk of delayed dermatological diagnosis.
   - **False Positive (dirt → "lesion"):** **Low risk** — resolved by washing with soap/water or a checkup.
5. **Responsible Use:**
   - Educational prototype / dataset quality filter **only** — **never** a diagnostic medical device.

<!--
Speaker Notes (Lisa — 1:00):
- Our ethical reflection directly dictates our ML design: because False Negatives are far worse than False Positives, Accuracy is not enough—we prioritize Lesion Recall, F2-Score, and an asymmetric clinical risk cost (5×FN + 1×FP).
-->

---

## 6. Pre-Defined Metrics & Evaluation Strategy

Why we chose these metrics **before** evaluating our models:

| Metric | Formula / Definition | Why It Fits SpotCheck AI |
| --- | --- | --- |
| **Lesion Recall (Sensitivity)** | $\text{TP} / (\text{TP} + \text{FN})$ | Primary safety metric: minimizes missed skin lesions |
| **F2-Score** | Weights Recall **2×** Precision | Balances safety with practical usability |
| **Asymmetric Risk Cost** | $5 \cdot \text{FN} + 1 \cdot \text{FP}$ | Quantifies unequal real-world consequences of errors |
| **ROC-AUC & PR-AUC** | Threshold-independent ranking | Separates ranking skill from threshold choice |
| **Calibration (ECE)** | Confidence vs. empirical accuracy | Tests whether softmax % can be trusted |

**Validation Rigor:** Stratified 5-Fold CV ($n = 316$) **+** completely untouched Held-Out Test Set ($n = 58$).

<!--
Speaker Notes (Chahed — 0:45):
- Every metric maps directly to either our safety priority or our scientific questions.
-->

---

## 7. RQ1 Results: Stratified 5-Fold Cross-Validation ($n = 316$)

![RQ1 Model Comparison](docs/rq1_model_comparison.svg)

| Model | Params | Accuracy (%) | Lesion Recall (%) | F2-Score (%) | ROC-AUC | CPU Latency | OOF Risk Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO11n-cls** | **1.53M** | **99.38 ± 1.40** | **99.38 ± 1.40** | **99.38 ± 1.40** | **0.9988** | **37.9 ms** | **6.0** (`1 FN, 1 FP`) |
| MobileNetV3-Small | 2.54M | 97.44 ± 3.34 | 95.52 ± 5.38 | 96.23 ± 4.65 | 0.9967 | 40.4 ms | 36.0 (`7 FN, 1 FP`) |

**Takeaway:** `YOLO11n-cls` beats `MobileNetV3-Small` by **+3.86 pp in Lesion Recall** and cuts clinical risk cost by **6×** — using **40% fewer parameters**!

<!--
Speaker Notes (Chahed — 1:00):
- On a single 80/20 split, YOLO11n achieved 100%, which can be overly optimistic.
- Stratified 5-Fold CV gives a far more honest picture: YOLO11n achieves 99.38% ± 1.40% across all folds (4/5 folds at 100%, only 1 FN and 1 FP in Fold 1), whereas MobileNetV3-Small dropped to 87.1% Lesion Recall in Fold 4 and missed 7 lesions overall.
-->

---

## 8. RQ2 Results: Domain & Camera-Bias Stress Test ($n = 58$)

![RQ2 Domain Bias Stress Test](docs/rq2_domain_bias.svg)

| Condition | Std YOLO11n Recall / F2 | Harm. YOLO11n Recall / F2 | Std / Harm ROC-AUC |
| --- | --- | --- | --- |
| **Clean (Baseline)** | 94.7% / 95.7% | 94.7% / 95.7% | 0.990 / **0.991** |
| **450px + JPEG Q55** | 92.1% / 93.6% | 92.1% / 93.6% | 0.984 / **0.992** |
| **60% Center Crop** | 89.5% / 91.4% | 89.5% / 91.4% | 0.978 / **0.995** |
| **Dim Warm Lighting** | **89.5% / 91.4%** | 18.4% / 22.0% | **0.961** / 0.900 |
| **Out-of-Focus Blur ($r=2.5$)** | **68.4% / 73.0%** | 21.1% / 25.0% | **0.942** / 0.870 |
| **Grayscale (No Color)** | 23.7% / 28.0% | **28.9% / 33.7%** | 0.838 / **0.901** |

<!--
Speaker Notes (Lisa — 1:15):
- RQ2 yielded three genuinely important scientific findings:
  1. Stripping high-res smartphone detail (450px + JPEG Q55) or dermatoscope corners (60% crop) barely hurts performance—so the model is NOT just memorizing black corners.
  2. Removing color (Grayscale) collapses Lesion Recall to 23.7%, and EVERY single error across all 6 stress tests is a False Negative (0 FP!). The model relies heavily on dermatoscopic color/illumination signatures.
  3. Interestingly, naïve domain-harmonized preprocessing stopped at Epoch 1 (100% harmonized val) and became severely miscalibrated under blur and dim lighting (ECE ~0.45–0.48), proving that preprocessing alone cannot replace collecting real smartphone photos of actual moles.
-->

---

## 9. RQ2 Key Insights: What Shortcuts Did the Model Actually Learn?

- **Robust to framing & resolution:** `93.1%–94.8%` accuracy even after 60% center cropping or JPEG Q55 downsampling.
- **Vulnerable to color & focus loss:** Grayscale collapses Lesion Recall (`94.7% → 23.7%`), blur drops it to `68.4%`.
- **100% Asymmetric Failure Mode:** Under *every* perturbation, errors are exclusively **False Negatives** (`FP = 0`) — degraded images drift toward `dirt_makeup`.
- **Honest Lesson on Bias Mitigation:** Naïve harmonization improved `ROC-AUC` on cropped/compressed/grayscale inputs (`0.901–0.995`) but under-trained (early stopping at Epoch 1) and miscalibrated on blur/low-light. **Real cure = diverse smartphone lesion photos.**

<!--
Speaker Notes (Lisa — 0:45):
- Summarizing RQ2 for the audience: honest stress testing revealed exactly where our model is strong and where it breaks—essential for responsible medical AI.
-->

---

## 10. RQ3 Results: Threshold Optimization & Calibration ($n = 58$)

![RQ3 Decision Threshold Trade-Off](docs/rq3_threshold_tradeoff.svg)

| Setting | Lesion Recall | Lesion Precision | F2-Score | FN / FP | Risk Cost ($5\text{FN}+\text{FP}$) |
| --- | ---: | ---: | ---: | :---: | ---: |
| **Default ($\tau = 0.50$)** | 94.74% | 100.00% | 95.74% | `2 / 0` | `10.0` |
| **Optimal Safety ($\tau^* = 0.35$)** | **97.37%** | **100.00%** | **97.88%** | **`1 / 0`** | **`5.0` (-50%)** |
| Aggressive ($\tau = 0.05$) | 97.37% | 92.50% | 96.35% | `1 / 3` | `8.0` |

**Calibration:** Overall **ECE = 0.0198** (`98.8%` mean conf vs. `98.2%` accuracy in the top bin).

<!--
Speaker Notes (Maria — 1:10):
- Handing over to Maria for RQ3, error analysis, and demo.
- Lowering the decision threshold on P(lesion) from 0.50 to 0.35 recovers a missed lesion with ZERO extra False Positives, boosting Lesion Recall from 94.74% to 97.37% and cutting our clinical risk cost in half (from 10.0 to 5.0).
- On the 316-image 5-Fold OOF pool, τ = 0.35 also introduces zero extra False Positives!
-->

---

## 11. RQ3 Deep Dive: Held-Out Error Case Analysis

Inspecting the **2 False Negatives** on the untouched 58-image test set:

| File | True Class | $P(\text{lesion})$ | $P(\text{dirt\_makeup})$ | Effect of Safety Mode ($\tau = 0.35$) |
| --- | --- | ---: | ---: | --- |
| `ISIC_0025484.jpg` | `lesion` | **42.05%** | 57.95% | **Rescued → Correctly flagged as Lesion!** |
| `ISIC_0025584.jpg` | `lesion` | **0.28%** | **99.72%** | **Still missed (overconfident failure)** |

**Why this matters ethically:**
- Threshold tuning rescues borderline uncertain cases (`42%`), halving FNR.
- Overconfident errors (`99.72%` wrong on `ISIC_0025584.jpg`) prove that **softmax confidence $\ne$ medical certainty** — reinforcing human verification (soap & water + dermatologist).

<!--
Speaker Notes (Maria — 0:50):
- This concrete comparison of two real test images tells the whole story of responsible medical AI: thresholding helps a lot on borderline predictions, but cannot eliminate rare high-confidence errors.
-->

---

## 12. Interactive Web Demo (Gradio + Safety-Threshold Control)

![SpotCheck AI Gradio Live Demo](docs/demo_pred_lesion.png)

- Instant local CPU inference (`~11–38 ms` model inference)
- **Interactive Safety Threshold $\tau$ slider** (directly integrating RQ3 into the UI!)
- Clear confidence breakdown, practical wipe-test advice, and permanent **Medical Disclaimer**

<!--
Speaker Notes (Maria — 0:45):
- We built a live Gradio web demo (`python main.py demo --lesion-threshold 0.35`) where anyone can upload a close-up photo, adjust the safety threshold τ, inspect both class probabilities, and read the medical disclaimer.
-->

---

## 13. Conclusion & Roadmap

### Key Achievements
- **RQ1:** `YOLO11n-cls` achieved **99.38% ± 1.40%** 5-Fold CV Accuracy & Lesion Recall, outperforming `MobileNetV3-Small` (`95.52%` Recall) with 40% fewer parameters.
- **RQ2:** Stress testing uncovered heavy **color/illumination reliance** (`23.7%` Recall in grayscale) and showed why preprocessing alone cannot substitute for cross-domain data.
- **RQ3:** Tuning $\tau = 0.50 \rightarrow 0.35$ raised held-out Lesion Recall to **97.37%** and halved clinical risk cost (`10.0 → 5.0`) with **0 False Positives**.
- **Ethics:** Full EXIF privacy audit, GDPR & provenance documentation, and transparent limitations.

### Next Steps
1. Collect ethically consented **smartphone photos of real moles/lesions** across **Fitzpatrick skin types I–VI**.
2. Add **session-grouped CV** and **image-quality gating** (reject blurry/dark uploads before prediction).
3. Publish demo & model card to **Hugging Face Spaces**.

<!--
Speaker Notes (All — 0:45):
- Thank you! We are happy to answer any questions about our architecture, cross-validation, bias stress tests, threshold tuning, or ethics assessment.
-->
