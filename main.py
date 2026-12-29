"""
SpotCheck AI — Skin Lesions vs. Dirt & Makeup Classifier (YOLO11 & Research Suite)
==================================================================================

End-to-end computer vision pipeline built with Python, Ultralytics YOLO11
(`yolo11n-cls.pt`), and PyTorch (`MobileNetV3-Small`) to distinguish biological
skin lesions from everyday surface dirt, makeup, ink, and smudges.

Dataset layout expected under `data/`:
    data/
    ├── train/
    │   ├── lesion/
    │   └── dirt_makeup/
    ├── val/
    │   ├── lesion/
    │   └── dirt_makeup/
    └── test/                # Unsorted held-out / blind-test folder

Usage (from terminal or PyCharm):
    python main.py check     # Step 1: Audit images, counts, resolutions, subgroups & EXIF privacy
    python main.py train     # Step 2: Fine-tune pretrained yolo11n-cls.pt on train/val
    python main.py eval      # Step 3: Evaluate on val/ (Recall, F2, ROC-AUC, PR-AUC, misclassified)
    python main.py predict   # Step 4: Run blind prediction on data/test/ + save labeled copies
    python main.py demo      # Step 5: Launch interactive Gradio upload demo
    python main.py all       # Run Steps 1 -> 4 in sequence (default when run with no args)

    # Academic Research Suite (3 Research Questions for 3-person group):
    python main.py rq1       # RQ1: Stratified 5-Fold CV & Backbone Comparison (YOLO11n vs MobileNetV3)
    python main.py rq2       # RQ2: Camera/Domain Bias & Perturbation Stress Test + Harmonization
    python main.py rq3       # RQ3: Asymmetric Error Costs, Calibration (ECE) & Threshold Optimization
    python main.py research  # Run RQ1 -> RQ2 -> RQ3 in sequence and export plots & summaries

Medical Disclaimer:
    SpotCheck AI is an educational demonstration project and NOT a medical device.
    An AI prediction never replaces a professional dermatologist's diagnosis.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps


# =============================================================================
# 1. PROJECT CONFIGURATION & CONSTANTS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"
DOCS_DIR = PROJECT_ROOT / "docs"
PREPARED_DATA_DIR = RUNS_DIR / "prepared_data"
RESEARCH_DIR = RUNS_DIR / "research"

# Pretrained YOLO11 nano image-classification backbone (fast on CPU & laptop hardware)
DEFAULT_BASE_MODEL = "yolo11n-cls.pt"
DEFAULT_RUN_NAME = "spotcheck"
HARMONIZED_RUN_NAME = "spotcheck_harmonized"

# Expected class folder names and their human-friendly presentation verdicts
EXPECTED_CLASSES = ("dirt_makeup", "lesion")
POSITIVE_CLASS = "lesion"  # Clinically critical class (False Negatives are most severe)
VERDICT_MAP = {
    "lesion": "Actual Skin Lesion!",
    "dirt_makeup": "Dirt / Makeup!",
}

# Banner colors (R, G, B) used when drawing labels onto review images
VERDICT_COLORS = {
    "lesion": (180, 45, 45),       # Crimson banner for skin lesion
    "dirt_makeup": (28, 115, 130), # Teal banner for dirt / makeup
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXIF_GPS_IFD_TAG = 34853  # Standard EXIF tag ID for GPSInfo block

# Asymmetric clinical risk weighting: missing a real lesion (FN) is weighted 5x
# higher than a false alarm on dirt/makeup (FP), which can be resolved by washing.
FN_RISK_WEIGHT = 5.0
FP_RISK_WEIGHT = 1.0

MEDICAL_DISCLAIMER = (
    "Medical Disclaimer: SpotCheck AI is an educational demonstration project "
    "and not a medical device. An AI prediction never replaces a professional "
    "diagnosis — any unclear, new, or changing skin spot should always be "
    "evaluated by a dermatologist."
)


# =============================================================================
# 2. SHARED UTILITY HELPERS & PURE-NUMPY METRICS ENGINE
# =============================================================================

def default_weights_path(run_name: str = DEFAULT_RUN_NAME) -> Path:
    """Return the standard path where YOLO saves the best fine-tuned weights."""
    return RUNS_DIR / "classify" / run_name / "weights" / "best.pt"


def get_device(requested: str = "auto") -> str:
    """Select GPU ('0') when CUDA is available, otherwise fall back to CPU."""
    if requested != "auto":
        return requested
    import torch

    return "0" if torch.cuda.is_available() else "cpu"


def iter_images(folder: Path) -> list[Path]:
    """Return a sorted list of image file paths inside a directory."""
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def format_verdict(class_name: str) -> str:
    """Map internal folder class name to the user-facing presentation verdict."""
    return VERDICT_MAP.get(class_name, class_name)


def infer_source_group(img_path: Path) -> str:
    """Classify an image's acquisition source from its filename prefix (no pixel access)."""
    name = img_path.name
    if name.startswith("ISIC_"):
        return "ISIC_dermatoscope"
    if name.startswith("WhatsApp"):
        return "WhatsApp_smartphone"
    if name.startswith("IMG_"):
        return "IMG_smartphone"
    return "other"


def infer_ground_truth_from_filename(img_path: Path) -> str | None:
    """
    Infer ground-truth class for the unsorted held-out `data/test/` folder
    strictly for post-hoc evaluation (never exposed to the model at inference).
    """
    name = img_path.name
    if name.startswith("ISIC_"):
        return "lesion"
    if name.startswith("IMG_") or name.startswith("WhatsApp"):
        return "dirt_makeup"
    return None


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a readable TrueType font if available, falling back to PIL's default."""
    candidate_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for font_path in candidate_paths:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


def save_annotated_image(
    src_path: Path,
    dst_path: Path,
    title_text: str,
    banner_color: tuple[int, int, int],
    subtitle_text: str | None = None,
    max_side: int = 1024,
) -> None:
    """
    Create a review-friendly labeled copy of an image with a colored header banner.

    Resizes very large smartphone photos down to `max_side` so review folders stay
    lightweight and consistent, while respecting EXIF camera orientation and
    stripping all EXIF metadata from the saved output.
    """
    with Image.open(src_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")

    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    width, height = img.size
    font_size = max(18, int(width * 0.038))
    sub_font_size = max(14, int(width * 0.028))
    font_main = load_font(font_size)
    font_sub = load_font(sub_font_size)

    padding = 14
    banner_height = font_size + padding * 2 + (sub_font_size + 8 if subtitle_text else 0)

    canvas = Image.new("RGB", (width, height + banner_height), color=banner_color)
    canvas.paste(img, (0, banner_height))

    draw = ImageDraw.Draw(canvas)
    draw.text((padding, padding), title_text, fill=(255, 255, 255), font=font_main)
    if subtitle_text:
        draw.text(
            (padding, padding + font_size + 6),
            subtitle_text,
            fill=(235, 240, 242),
            font=font_sub,
        )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst_path, quality=92)


def load_yolo_model(weights: Path):
    """Load a trained YOLO11 classification model with a helpful error if missing."""
    from ultralytics import YOLO

    if not weights.exists():
        raise FileNotFoundError(
            f"Trained model weights not found at: {weights}\n"
            f"Run `python main.py train` first, or pass `--weights /path/to/best.pt`."
        )
    return YOLO(str(weights))


def predict_yolo_lesion_prob(
    model,
    image: Image.Image,
    imgsz: int = 224,
    device: str = "cpu",
) -> tuple[float, float]:
    """Run YOLO11 classification on a PIL RGB image and return (prob_lesion, prob_dirt)."""
    result = model.predict(
        source=image,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )[0]
    probs = result.probs.data.tolist()
    names = result.names
    class_probs = {names[i]: float(probs[i]) for i in range(len(probs))}
    return class_probs.get("lesion", 0.0), class_probs.get("dirt_makeup", 0.0)


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC via the Mann-Whitney U rank statistic (exact, no sklearn needed)."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Pairwise comparison: 1.0 if pos > neg, 0.5 if tie
    diff = pos[:, None] - neg[None, :]
    auc = (np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg))
    return float(auc)


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Average Precision (PR-AUC) for the positive class (`lesion`)."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1)
    recalls = tp_cum / n_pos
    # Step-wise average precision: sum of precision_k * delta_recall_k
    prev_recalls = np.concatenate(([0.0], recalls[:-1]))
    return float(np.sum((recalls - prev_recalls) * precisions))


def compute_ece(y_true: np.ndarray, y_prob_pos: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    """
    Compute Expected Calibration Error (ECE) on predicted top-1 confidence.

    Measures the average gap between predicted confidence and empirical accuracy.
    Lower is better (0.0 = perfectly calibrated).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob_pos = np.asarray(y_prob_pos, dtype=float)
    y_pred = (y_prob_pos >= 0.5).astype(int)
    conf = np.where(y_pred == 1, y_prob_pos, 1.0 - y_prob_pos)
    correct = (y_pred == y_true).astype(float)

    n = len(y_true)
    if n == 0:
        return 0.0, []

    ece = 0.0
    bins_info: list[dict] = []
    edges = np.linspace(0.5, 1.0, n_bins + 1)  # Binary top-1 confidence lives in [0.5, 1.0]
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(conf[mask]))
        avg_acc = float(np.mean(correct[mask]))
        ece += (count / n) * abs(avg_acc - avg_conf)
        bins_info.append(
            {
                "bin": f"{lo:.2f}-{hi:.2f}",
                "count": count,
                "mean_confidence": round(avg_conf, 4),
                "empirical_accuracy": round(avg_acc, 4),
                "gap": round(abs(avg_acc - avg_conf), 4),
            }
        )
    return float(ece), bins_info


def compute_binary_metrics(
    y_true: Iterable[int],
    y_prob_lesion: Iterable[float],
    threshold: float = 0.50,
    fn_weight: float = FN_RISK_WEIGHT,
    fp_weight: float = FP_RISK_WEIGHT,
) -> dict:
    """
    Compute comprehensive binary classification metrics with `lesion` as the
    positive class (1) and `dirt_makeup` as the negative class (0).

    Includes clinically motivated metrics:
      - Lesion Recall (Sensitivity): 1 - FNR (minimizing missed lesions)
      - F2-Score: weights Recall 2x higher than Precision
      - Asymmetric Risk Cost: fn_weight * FN + fp_weight * FP
      - ROC-AUC, PR-AUC, and Expected Calibration Error (ECE)
    """
    yt = np.asarray(list(y_true), dtype=int)
    yp = np.asarray(list(y_prob_lesion), dtype=float)
    pred = (yp >= threshold).astype(int)

    tp = int(np.sum((yt == 1) & (pred == 1)))
    fn = int(np.sum((yt == 1) & (pred == 0)))
    tn = int(np.sum((yt == 0) & (pred == 0)))
    fp = int(np.sum((yt == 0) & (pred == 1)))
    total = len(yt)

    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    fnr = fn / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    beta2 = 4.0  # beta = 2 -> Recall weighted 2x higher than Precision
    f2 = ((1 + beta2) * precision * recall / (beta2 * precision + recall)) if (precision + recall) else 0.0

    roc_auc = compute_roc_auc(yt, yp)
    pr_auc = compute_pr_auc(yt, yp)
    ece, _ = compute_ece(yt, yp)
    risk_cost = fn_weight * fn + fp_weight * fp
    mean_conf = float(np.mean(np.where(pred == 1, yp, 1.0 - yp))) if total else 0.0

    return {
        "threshold": round(float(threshold), 3),
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "lesion_recall": round(recall, 4),
        "lesion_precision": round(precision, 4),
        "specificity": round(specificity, 4),
        "fnr": round(fnr, 4),
        "fpr": round(fpr, 4),
        "f1": round(f1, 4),
        "f2": round(f2, 4),
        "roc_auc": round(roc_auc, 4) if not math.isnan(roc_auc) else None,
        "pr_auc": round(pr_auc, 4) if not math.isnan(pr_auc) else None,
        "ece": round(ece, 4),
        "mean_confidence": round(mean_conf, 4),
        "risk_cost": round(risk_cost, 2),
    }


def prepare_training_data(
    source_data_dir: Path = DATA_DIR,
    prepared_dir: Path = PREPARED_DATA_DIR,
    max_side: int = 384,
) -> Path:
    """
    Maintain an exact 1-to-1, EXIF-stripped & EXIF-oriented resized copy of `train/` and `val/`.

    Why this matters:
      - Privacy: Pillow re-encoding strips all raw EXIF camera/timestamp metadata.
      - Speed: Capping the longest side to `max_side=384` keeps ample detail for
        `imgsz=224`, speeds up CPU epochs ~3-4x, and leaves `data/` untouched.
      - Consistency: Stale files and Ultralytics `.cache` files are cleaned automatically.
    """
    converted = 0
    reused = 0
    removed = 0

    for split in ("train", "val"):
        split_changed = False
        for cls_name in EXPECTED_CLASSES:
            src_cls_dir = source_data_dir / split / cls_name
            dst_cls_dir = prepared_dir / split / cls_name
            dst_cls_dir.mkdir(parents=True, exist_ok=True)

            expected_files: set[Path] = set()
            for src_img in iter_images(src_cls_dir):
                ext_tag = src_img.suffix.lstrip(".").lower()
                dst_img = dst_cls_dir / f"{src_img.stem}__{ext_tag}.jpg"
                expected_files.add(dst_img)

                if dst_img.exists() and dst_img.stat().st_mtime >= src_img.stat().st_mtime:
                    reused += 1
                    continue

                with Image.open(src_img) as raw_img:
                    img = ImageOps.exif_transpose(raw_img).convert("RGB")
                if max(img.size) > max_side:
                    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                # Saving without passing `exif=` strips all EXIF metadata
                img.save(dst_img, format="JPEG", quality=92)
                converted += 1
                split_changed = True

            for existing in dst_cls_dir.iterdir():
                if existing.is_file() and existing not in expected_files:
                    existing.unlink()
                    removed += 1
                    split_changed = True

        cache_file = prepared_dir / f"{split}.cache"
        if split_changed and cache_file.exists():
            cache_file.unlink()

    print(
        f"Prepared EXIF-stripped training copy in {prepared_dir} "
        f"(max_side={max_side}px | resized={converted}, cached={reused}, removed_stale={removed})"
    )
    return prepared_dir


# =============================================================================
# 3. LIGHTWEIGHT PURE-PYTHON SVG PLOTTERS (Zero matplotlib dependency)
# =============================================================================

def _svg_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def save_grouped_bar_svg(
    out_path: Path,
    title: str,
    subtitle: str,
    categories: list[str],
    series: list[tuple[str, str, list[float], list[float] | None]],
    y_min: float = 0.0,
    y_max: float = 100.0,
    y_label: str = "Score (%)",
) -> None:
    """
    Generate a clean grouped bar chart SVG with optional ±std error bars.

    Each entry in `series` is (label, hex_color, values, stds_or_None).
    """
    width, height = 860, 440
    margin_l, margin_r, margin_t, margin_b = 75, 30, 88, 92
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin_l}" y="30" font-family="DejaVu Sans, Arial, sans-serif" font-size="18" font-weight="bold" fill="#1a242f">{_svg_escape(title)}</text>',
        f'<text x="{margin_l}" y="52" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" fill="#52606d">{_svg_escape(subtitle)}</text>',
    ]

    # Legend
    lx = margin_l
    for name, color, _, _ in series:
        lines.append(f'<rect x="{lx}" y="64" width="14" height="12" rx="2" fill="{color}"/>')
        lines.append(
            f'<text x="{lx + 20}" y="74" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" fill="#243b53">{_svg_escape(name)}</text>'
        )
        lx += max(150, len(name) * 8 + 40)

    # Horizontal grid & Y axis ticks
    n_ticks = 5
    for i in range(n_ticks + 1):
        val = y_min + (y_max - y_min) * (i / n_ticks)
        y = margin_t + plot_h - (i / n_ticks) * plot_h
        lines.append(f'<line x1="{margin_l}" y1="{y:.1f}" x2="{width - margin_r}" y2="{y:.1f}" stroke="#e4e7eb" stroke-width="1"/>')
        lines.append(
            f'<text x="{margin_l - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#52606d">{val:.0f}</text>'
        )

    # Axes
    lines.append(f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t + plot_h}" stroke="#7b8794" stroke-width="1.2"/>')
    lines.append(f'<line x1="{margin_l}" y1="{margin_t + plot_h}" x2="{width - margin_r}" y2="{margin_t + plot_h}" stroke="#7b8794" stroke-width="1.2"/>')
    lines.append(
        f'<text x="20" y="{margin_t + plot_h / 2:.1f}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" fill="#334e68" transform="rotate(-90 20 {margin_t + plot_h / 2:.1f})">{_svg_escape(y_label)}</text>'
    )

    n_cats = len(categories)
    n_ser = len(series)
    group_w = plot_w / max(n_cats, 1)
    bar_pad = 8
    bar_w = min(44.0, (group_w * 0.74) / max(n_ser, 1))

    for ci, cat in enumerate(categories):
        cx = margin_l + (ci + 0.5) * group_w
        total_bars_w = n_ser * bar_w + (n_ser - 1) * 4
        start_x = cx - total_bars_w / 2

        for si, (_, color, vals, stds) in enumerate(series):
            v = vals[ci]
            clamped = max(y_min, min(y_max, v))
            frac = (clamped - y_min) / max(y_max - y_min, 1e-9)
            bh = frac * plot_h
            bx = start_x + si * (bar_w + 4)
            by = margin_t + plot_h - bh

            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{color}" opacity="0.92"/>')
            lines.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{max(margin_t - 4, by - 6):.1f}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="10.5" font-weight="bold" fill="#243b53">{v:.1f}%</text>'
            )

            if stds is not None and stds[ci] > 0:
                sd = stds[ci]
                y_hi = margin_t + plot_h - (min(y_max, v + sd) - y_min) / (y_max - y_min) * plot_h
                y_lo = margin_t + plot_h - (max(y_min, v - sd) - y_min) / (y_max - y_min) * plot_h
                ex = bx + bar_w / 2
                lines.append(f'<line x1="{ex:.1f}" y1="{y_hi:.1f}" x2="{ex:.1f}" y2="{y_lo:.1f}" stroke="#102a43" stroke-width="1.4"/>')
                lines.append(f'<line x1="{ex - 4:.1f}" y1="{y_hi:.1f}" x2="{ex + 4:.1f}" y2="{y_hi:.1f}" stroke="#102a43" stroke-width="1.4"/>')
                lines.append(f'<line x1="{ex - 4:.1f}" y1="{y_lo:.1f}" x2="{ex + 4:.1f}" y2="{y_lo:.1f}" stroke="#102a43" stroke-width="1.4"/>')

        # Category label (supports two-line labels split by '\n')
        parts = cat.split("\n")
        for pi, part in enumerate(parts):
            lines.append(
                f'<text x="{cx:.1f}" y="{margin_t + plot_h + 20 + pi * 15:.1f}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="11.5" fill="#243b53">{_svg_escape(part)}</text>'
            )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def save_threshold_curve_svg(
    out_path: Path,
    title: str,
    subtitle: str,
    thresholds: list[float],
    curves: list[tuple[str, str, list[float]]],
    highlight_threshold: float | None = None,
) -> None:
    """Generate a clean multi-line SVG chart for RQ3 threshold tradeoff curves."""
    width, height = 860, 440
    margin_l, margin_r, margin_t, margin_b = 75, 35, 88, 70
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin_l}" y="30" font-family="DejaVu Sans, Arial, sans-serif" font-size="18" font-weight="bold" fill="#1a242f">{_svg_escape(title)}</text>',
        f'<text x="{margin_l}" y="52" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" fill="#52606d">{_svg_escape(subtitle)}</text>',
    ]

    # Legend
    lx = margin_l
    for name, color, _ in curves:
        lines.append(f'<line x1="{lx}" y1="70" x2="{lx + 18}" y2="70" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<circle cx="{lx + 9}" cy="70" r="3.5" fill="{color}"/>')
        lines.append(
            f'<text x="{lx + 24}" y="74" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" fill="#243b53">{_svg_escape(name)}</text>'
        )
        lx += max(155, len(name) * 7.5 + 38)

    # Grid & Y ticks (0 to 100%)
    for i in range(6):
        val = i * 20
        y = margin_t + plot_h - (val / 100.0) * plot_h
        lines.append(f'<line x1="{margin_l}" y1="{y:.1f}" x2="{width - margin_r}" y2="{y:.1f}" stroke="#e4e7eb" stroke-width="1"/>')
        lines.append(
            f'<text x="{margin_l - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#52606d">{val}%</text>'
        )

    # X ticks
    x_min, x_max = min(thresholds), max(thresholds)
    def tx(val: float) -> float:
        return margin_l + ((val - x_min) / max(x_max - x_min, 1e-9)) * plot_w

    def ty(val: float) -> float:
        return margin_t + plot_h - (max(0.0, min(100.0, val)) / 100.0) * plot_h

    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        if x_min <= t <= x_max:
            x = tx(t)
            lines.append(f'<line x1="{x:.1f}" y1="{margin_t}" x2="{x:.1f}" y2="{margin_t + plot_h}" stroke="#f0f4f8" stroke-width="1"/>')
            lines.append(
                f'<text x="{x:.1f}" y="{margin_t + plot_h + 20:.1f}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="11" fill="#52606d">{t:.1f}</text>'
            )

    # Reference vertical lines: default 0.50 and highlighted optimal safety threshold
    x50 = tx(0.50)
    lines.append(f'<line x1="{x50:.1f}" y1="{margin_t}" x2="{x50:.1f}" y2="{margin_t + plot_h}" stroke="#9fb3c8" stroke-width="1.4" stroke-dasharray="5,4"/>')
    lines.append(
        f'<text x="{x50 + 4:.1f}" y="{margin_t + 14:.1f}" font-family="DejaVu Sans, Arial, sans-serif" font-size="10.5" fill="#627d98">Default (0.50)</text>'
    )

    if highlight_threshold is not None:
        xh = tx(highlight_threshold)
        lines.append(f'<line x1="{xh:.1f}" y1="{margin_t}" x2="{xh:.1f}" y2="{margin_t + plot_h}" stroke="#b42d2d" stroke-width="1.8" stroke-dasharray="4,3"/>')
        lines.append(
            f'<text x="{xh + 4:.1f}" y="{margin_t + 30:.1f}" font-family="DejaVu Sans, Arial, sans-serif" font-size="10.5" font-weight="bold" fill="#b42d2d">Optimal Safety ({highlight_threshold:.2f})</text>'
        )

    # Axes
    lines.append(f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t + plot_h}" stroke="#7b8794" stroke-width="1.2"/>')
    lines.append(f'<line x1="{margin_l}" y1="{margin_t + plot_h}" x2="{width - margin_r}" y2="{margin_t + plot_h}" stroke="#7b8794" stroke-width="1.2"/>')
    lines.append(
        f'<text x="{margin_l + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" fill="#334e68">Decision Threshold τ on P(lesion)</text>'
    )
    lines.append(
        f'<text x="20" y="{margin_t + plot_h / 2:.1f}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" fill="#334e68" transform="rotate(-90 20 {margin_t + plot_h / 2:.1f})">Metric (%)</text>'
    )

    # Curves
    for _, color, vals in curves:
        pts = " ".join(f"{tx(t):.1f},{ty(v):.1f}" for t, v in zip(thresholds, vals))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{pts}"/>')
        for t, v in zip(thresholds, vals):
            lines.append(f'<circle cx="{tx(t):.1f}" cy="{ty(v):.1f}" r="3.2" fill="{color}"/>')

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# 4. STEP 1 — DATA, SUBGROUP & PRIVACY (EXIF) AUDIT
# =============================================================================

def _inspect_image_list(paths: Iterable[Path]) -> dict:
    """Verify images can be opened and collect size, format, source, and aggregate EXIF counts."""
    corrupted: list[Path] = []
    extensions: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    widths: list[int] = []
    heights: list[int] = []
    exif_count = 0
    gps_count = 0

    for img_path in paths:
        extensions[img_path.suffix.lower()] += 1
        sources[infer_source_group(img_path)] += 1
        try:
            with Image.open(img_path) as img:
                img.verify()
            with Image.open(img_path) as img:
                exif = img.getexif()
                if exif and len(exif) > 0:
                    exif_count += 1
                    if EXIF_GPS_IFD_TAG in exif:
                        gps_count += 1
                w, h = ImageOps.exif_transpose(img).size
                widths.append(w)
                heights.append(h)
        except Exception:
            corrupted.append(img_path)

    return {
        "count": len(widths) + len(corrupted),
        "valid": len(widths),
        "corrupted": corrupted,
        "extensions": dict(extensions),
        "sources": dict(sources),
        "exif_count": exif_count,
        "gps_count": gps_count,
        "min_res": (min(widths), min(heights)) if widths else (0, 0),
        "max_res": (max(widths), max(heights)) if widths else (0, 0),
    }


def check_dataset(data_dir: Path = DATA_DIR) -> bool:
    """
    Audit the dataset directory before training.

    Checks:
      - Expected `train/<class>`, `val/<class>`, and `test/` folders exist
      - Every image file is valid and readable
      - Class balance and train/val split ratio
      - Resolution, format, and acquisition-source subgroups (camera bias check)
      - Aggregate EXIF / GPS privacy audit (never prints raw EXIF values)
    """
    print("\n" + "=" * 76)
    print("STEP 1: DATASET, SUBGROUP & PRIVACY (EXIF) AUDIT")
    print("=" * 76)
    print(f"Dataset directory: {data_dir}")

    all_ok = True
    split_totals: dict[str, int] = {}
    total_exif = 0
    total_gps = 0
    total_images = 0

    for split in ("train", "val"):
        split_dir = data_dir / split
        if not split_dir.exists():
            print(f"[ERROR] Missing split folder: {split_dir}")
            all_ok = False
            continue

        split_count = 0
        print(f"\n[{split.upper()}]")
        for cls_name in EXPECTED_CLASSES:
            cls_dir = split_dir / cls_name
            if not cls_dir.exists():
                print(f"  [ERROR] Missing class folder: {cls_dir}")
                all_ok = False
                continue

            stats = _inspect_image_list(iter_images(cls_dir))
            split_count += stats["valid"]
            total_images += stats["valid"]
            total_exif += stats["exif_count"]
            total_gps += stats["gps_count"]
            print(
                f"  - {cls_name:<12}: {stats['valid']:>3} valid "
                f"| ext={stats['extensions']} "
                f"| res={stats['min_res'][0]}x{stats['min_res'][1]}..{stats['max_res'][0]}x{stats['max_res'][1]}"
            )
            print(
                f"    sources={stats['sources']} "
                f"| EXIF tags present={stats['exif_count']}/{stats['valid']} (GPS={stats['gps_count']})"
            )
            if stats["corrupted"]:
                all_ok = False
                print(f"    [WARNING] {len(stats['corrupted'])} corrupted file(s):")
                for bad in stats["corrupted"]:
                    print(f"      * {bad}")

        split_totals[split] = split_count

    train_n = split_totals.get("train", 0)
    val_n = split_totals.get("val", 0)
    if train_n + val_n > 0:
        train_pct = 100.0 * train_n / (train_n + val_n)
        val_pct = 100.0 * val_n / (train_n + val_n)
        print(
            f"\nTrain / Val Split : {train_n} / {val_n} "
            f"({train_pct:.1f}% / {val_pct:.1f}%)"
        )

    test_dir = data_dir / "test"
    print("\n[TEST (Unsorted Held-Out / Blind Prediction Folder)]")
    if test_dir.exists():
        test_stats = _inspect_image_list(iter_images(test_dir))
        total_images += test_stats["valid"]
        total_exif += test_stats["exif_count"]
        total_gps += test_stats["gps_count"]
        print(
            f"  - test        : {test_stats['valid']:>3} valid "
            f"| ext={test_stats['extensions']} "
            f"| res={test_stats['min_res'][0]}x{test_stats['min_res'][1]}..{test_stats['max_res'][0]}x{test_stats['max_res'][1]}"
        )
        print(
            f"    sources={test_stats['sources']} "
            f"| EXIF tags present={test_stats['exif_count']}/{test_stats['valid']} (GPS={test_stats['gps_count']})"
        )
        if test_stats["corrupted"]:
            all_ok = False
            print(f"    [WARNING] {len(test_stats['corrupted'])} corrupted file(s) in test/")
    else:
        print(f"  [WARNING] Blind test folder not found at: {test_dir}")

    print("\n[PRIVACY & BIAS SUMMARY]")
    print(f"  - Raw dataset EXIF metadata : {total_exif}/{total_images} images contain EXIF tags (GPS tags: {total_gps})")
    print("  - Training copy anonymization: `prepare_training_data()` re-encodes via PIL, stripping 100% of EXIF tags.")
    print(
        "  - Domain/Camera Bias Warning : All `lesion` images are 600x450 ISIC dermatoscope photos, while\n"
        "    `dirt_makeup` images are smartphone/WhatsApp photos. Run `python main.py rq2` to quantify this bias."
    )
    return all_ok


# =============================================================================
# 5. STEP 2 — TRAINING (Transfer Learning with Pretrained YOLO11-cls)
# =============================================================================

def train_model(
    data_dir: Path = DATA_DIR,
    base_model: str = DEFAULT_BASE_MODEL,
    run_name: str = DEFAULT_RUN_NAME,
    epochs: int = 15,
    imgsz: int = 224,
    batch: int = 16,
    patience: int = 6,
    device: str = "auto",
    cache: bool = True,
    workers: int = 4,
    pre_resize: bool = True,
    seed: int = 42,
    project_dir: Path | None = None,
) -> Path:
    """Fine-tune a pretrained YOLO11 classification backbone (`yolo11n-cls.pt`)."""
    from ultralytics import YOLO

    resolved_device = get_device(device)

    print("\n" + "=" * 76)
    print(f"STEP 2: FINE-TUNING YOLO11 CLASSIFICATION MODEL ({run_name})")
    print("=" * 76)

    train_data_dir = prepare_training_data(data_dir) if pre_resize else data_dir
    out_project = project_dir or (RUNS_DIR / "classify")

    print(f"Base model : {base_model}")
    print(f"Train data : {train_data_dir}")
    print(f"Device     : {resolved_device}")
    print(
        f"Hyperparams: epochs={epochs}, imgsz={imgsz}, batch={batch}, "
        f"patience={patience}, cache={cache}, seed={seed}"
    )

    model = YOLO(base_model)
    results = model.train(
        data=str(train_data_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        device=resolved_device,
        cache="ram" if cache else False,
        workers=workers,
        seed=seed,
        project=str(out_project),
        name=run_name,
        exist_ok=True,
        hsv_h=0.02,
        hsv_s=0.40,
        hsv_v=0.40,
        degrees=15.0,
        fliplr=0.50,
        flipud=0.50,
        erasing=0.20,
        plots=True,
    )

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    print(f"\nTraining complete! Best weights saved to: {best_weights}")
    return best_weights


# =============================================================================
# 6. STEP 3 — VALIDATION & ERROR ANALYSIS (Extended Clinical Metrics)
# =============================================================================

def evaluate_model(
    weights: Path,
    data_dir: Path = DATA_DIR,
    imgsz: int = 224,
    device: str = "auto",
    lesion_threshold: float = 0.50,
) -> dict:
    """
    Evaluate the fine-tuned model on `data/val/` with clinically justified metrics.

    Computes:
      - Confusion matrix (TP, FP, TN, FN with `lesion` as positive class)
      - Accuracy, Lesion Recall (Sensitivity), Lesion Precision, Specificity
      - F1-Score, F2-Score (weights Recall 2x higher than Precision), ROC-AUC, PR-AUC, ECE
      - Saves annotated copies of any misclassified validation images
    """
    resolved_device = get_device(device)
    model = load_yolo_model(weights)

    print("\n" + "=" * 76)
    print("STEP 3: VALIDATION & ERROR ANALYSIS")
    print("=" * 76)
    print(f"Weights          : {weights}")
    print(f"Device           : {resolved_device}")
    print(f"Lesion threshold : {lesion_threshold:.2f}")

    val_source = PREPARED_DATA_DIR if (PREPARED_DATA_DIR / "val").exists() else data_dir
    val_metrics = model.val(
        data=str(val_source),
        imgsz=imgsz,
        device=resolved_device,
        split="val",
        plots=True,
    )

    val_dir = data_dir / "val"
    misclassified_dir = weights.parent.parent / "misclassified"
    y_true: list[int] = []
    y_prob_lesion: list[float] = []
    misclassified: list[tuple[Path, str, str, float]] = []

    for true_cls in EXPECTED_CLASSES:
        for img_path in iter_images(val_dir / true_cls):
            with Image.open(img_path) as raw_img:
                clean_img = ImageOps.exif_transpose(raw_img).convert("RGB")
            prob_lesion, prob_dirt = predict_yolo_lesion_prob(
                model, clean_img, imgsz=imgsz, device=resolved_device
            )
            pred_cls = "lesion" if prob_lesion >= lesion_threshold else "dirt_makeup"
            conf = prob_lesion if pred_cls == "lesion" else prob_dirt

            y_true.append(1 if true_cls == "lesion" else 0)
            y_prob_lesion.append(prob_lesion)

            if pred_cls != true_cls:
                misclassified.append((img_path, true_cls, pred_cls, conf))
                save_annotated_image(
                    src_path=img_path,
                    dst_path=misclassified_dir / f"true-{true_cls}__pred-{pred_cls}__{img_path.name}",
                    title_text=f"PRED: {format_verdict(pred_cls)} ({conf * 100:.1f}%)",
                    subtitle_text=f"TRUE: {format_verdict(true_cls)} | File: {img_path.name}",
                    banner_color=(160, 40, 40),
                )

    metrics = compute_binary_metrics(y_true, y_prob_lesion, threshold=lesion_threshold)
    print(f"\nValidation Top-1 Accuracy : {metrics['accuracy'] * 100:.2f}% ({metrics['tp'] + metrics['tn']}/{metrics['total']})")
    print(f"Ultralytics val top1      : {val_metrics.top1 * 100:.2f}%")
    print(
        f"Clinical Metrics (lesion=pos) : "
        f"Recall={metrics['lesion_recall'] * 100:.2f}% | "
        f"Precision={metrics['lesion_precision'] * 100:.2f}% | "
        f"F1={metrics['f1'] * 100:.2f}% | "
        f"F2={metrics['f2'] * 100:.2f}% | "
        f"ROC-AUC={metrics['roc_auc']:.4f} | "
        f"PR-AUC={metrics['pr_auc']:.4f} | "
        f"ECE={metrics['ece']:.4f}"
    )

    print("\nConfusion Matrix (rows = True, cols = Predicted):")
    print(f"{'True \\ Pred':<15}{'dirt_makeup':>14}{'lesion':>14}")
    print("-" * 43)
    print(f"{'dirt_makeup':<15}{metrics['tn']:>14}{metrics['fp']:>14}")
    print(f"{'lesion':<15}{metrics['fn']:>14}{metrics['tp']:>14}")

    if misclassified:
        print(f"\nSaved {len(misclassified)} misclassified image(s) for review in: {misclassified_dir}")
        for img_path, true_cls, pred_cls, conf in misclassified:
            print(f"  * {img_path.name}: true={true_cls}, pred={pred_cls} ({conf * 100:.1f}%)")
    else:
        print("\nZero misclassifications on the validation set!")

    return metrics


# =============================================================================
# 7. STEP 4 — BLIND TEST PREDICTION (Supports Custom Safety Threshold)
# =============================================================================

def predict_blind_test(
    weights: Path,
    source: Path = DATA_DIR / "test",
    output_dir: Path = RUNS_DIR / "blind_test",
    imgsz: int = 224,
    device: str = "auto",
    lesion_threshold: float = 0.50,
) -> Path:
    """
    Run blind prediction on an unsorted image folder (or a single image).

    Supports `--lesion-threshold` (default 0.50; lower values like 0.30 enable
    a Safety-First mode that prioritizes Lesion Recall to minimize False Negatives).
    """
    resolved_device = get_device(device)
    model = load_yolo_model(weights)

    if source.is_file():
        image_paths = [source]
    elif source.is_dir():
        image_paths = iter_images(source)
    else:
        raise FileNotFoundError(f"Prediction source not found: {source}")

    if not image_paths:
        raise RuntimeError(f"No supported images found in: {source}")

    print("\n" + "=" * 76)
    print("STEP 4: BLIND TEST PREDICTION")
    print("=" * 76)
    print(f"Weights          : {weights}")
    print(f"Source           : {source} ({len(image_paths)} image(s))")
    print(f"Output dir       : {output_dir}")
    print(f"Lesion threshold : {lesion_threshold:.2f}")

    labeled_dir = output_dir / "labeled"
    labeled_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "predictions.csv"

    rows: list[dict] = []
    verdict_counts: Counter[str] = Counter()

    for img_path in image_paths:
        with Image.open(img_path) as raw_img:
            clean_img = ImageOps.exif_transpose(raw_img).convert("RGB")

        prob_lesion, prob_dirt = predict_yolo_lesion_prob(
            model, clean_img, imgsz=imgsz, device=resolved_device
        )
        pred_cls = "lesion" if prob_lesion >= lesion_threshold else "dirt_makeup"
        conf = prob_lesion if pred_cls == "lesion" else prob_dirt
        verdict = format_verdict(pred_cls)
        verdict_counts[pred_cls] += 1

        out_image = labeled_dir / f"{pred_cls}__{img_path.stem}.jpg"
        save_annotated_image(
            src_path=img_path,
            dst_path=out_image,
            title_text=f"{verdict}  ({conf * 100:.1f}%)",
            subtitle_text=f"File: {img_path.name} | τ={lesion_threshold:.2f}",
            banner_color=VERDICT_COLORS.get(pred_cls, (60, 60, 60)),
        )

        rows.append(
            {
                "filename": img_path.name,
                "predicted_class": pred_cls,
                "verdict": verdict,
                "confidence": round(conf, 4),
                "prob_lesion": round(prob_lesion, 4),
                "prob_dirt_makeup": round(prob_dirt, 4),
                "lesion_threshold": round(lesion_threshold, 3),
                "labeled_image": str(out_image.relative_to(PROJECT_ROOT)),
            }
        )

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nBlind Prediction Summary:")
    for cls_name in EXPECTED_CLASSES:
        print(f"  - {format_verdict(cls_name):<22} ({cls_name}): {verdict_counts[cls_name]}")
    print(f"\nLabeled review images : {labeled_dir}")
    print(f"CSV summary report    : {csv_path}")
    return csv_path


# =============================================================================
# 8. STEP 5 — INTERACTIVE WEB DEMO (Gradio with Safety-Threshold Control)
# =============================================================================

def build_demo_interface(
    weights: Path,
    imgsz: int = 224,
    device: str = "auto",
    default_threshold: float = 0.50,
):
    """Build the Gradio interactive demo app with optional safety-threshold control."""
    import gradio as gr

    resolved_device = get_device(device)
    model = load_yolo_model(weights)

    def classify_photo(image: Image.Image | None, lesion_threshold: float) -> tuple[str, dict[str, float]]:
        if image is None:
            return "Upload a photo of a skin spot to get a prediction.", {}

        clean_img = ImageOps.exif_transpose(image).convert("RGB")
        prob_lesion, prob_dirt = predict_yolo_lesion_prob(
            model, clean_img, imgsz=imgsz, device=resolved_device
        )
        pred_cls = "lesion" if prob_lesion >= lesion_threshold else "dirt_makeup"
        conf = prob_lesion if pred_cls == "lesion" else prob_dirt
        verdict = format_verdict(pred_cls)

        if pred_cls == "lesion":
            advice = (
                "This spot resembles a biological skin lesion. "
                "If it is new, changing, or uncertain, consider having a dermatologist examine it."
            )
        else:
            advice = (
                "This spot resembles external dirt, makeup, ink, or a surface smudge. "
                "Try washing gently with soap and water — if it stays put, monitor it or consult a doctor."
            )

        verdict_md = (
            f"## Verdict: {verdict}\n"
            f"**Confidence:** {conf * 100:.1f}%  *(Decision threshold on P(lesion): τ = {lesion_threshold:.2f})*\n\n"
            f"{advice}"
        )

        label_scores = {
            format_verdict("lesion"): float(prob_lesion),
            format_verdict("dirt_makeup"): float(prob_dirt),
        }
        return verdict_md, label_scores

    return gr.Interface(
        fn=classify_photo,
        inputs=[
            gr.Image(type="pil", label="Upload a Skin Spot Photo"),
            gr.Slider(
                minimum=0.10,
                maximum=0.90,
                value=default_threshold,
                step=0.05,
                label="Lesion Safety Threshold τ (lower = fewer missed lesions / higher Recall)",
            ),
        ],
        outputs=[
            gr.Markdown(label="SpotCheck AI Verdict"),
            gr.Label(num_top_classes=2, label="Class Probabilities"),
        ],
        title="SpotCheck AI — Skin Lesion vs. Dirt & Makeup",
        description=(
            "Upload a close-up photo of a spot on skin. SpotCheck AI uses a fine-tuned "
            "**YOLO11 (`yolo11n-cls`)** classifier to tell biological skin lesions apart "
            "from surface dirt, makeup, ink, and smudges."
        ),
        article=f"> **{MEDICAL_DISCLAIMER}**",
        flagging_mode="never",
    )


def launch_demo(
    weights: Path,
    imgsz: int = 224,
    device: str = "auto",
    port: int = 7860,
    share: bool = False,
    lesion_threshold: float = 0.50,
) -> None:
    """Launch the local Gradio web demo in the browser."""
    print("\n" + "=" * 76)
    print("STEP 5: LAUNCHING SPOTCHECK AI INTERACTIVE DEMO")
    print("=" * 76)
    print(f"Weights          : {weights}")
    print(f"Safety threshold : {lesion_threshold:.2f}")
    app = build_demo_interface(
        weights=weights,
        imgsz=imgsz,
        device=device,
        default_threshold=lesion_threshold,
    )
    app.launch(server_port=port, share=share)


# =============================================================================
# 9. RESEARCH SUITE — RQ1: STRATIFIED 5-FOLD CV & ARCHITECTURE COMPARISON
# =============================================================================

def _make_stratified_folds(
    items_by_class: dict[str, list[Path]],
    k: int = 5,
    seed: int = 42,
) -> list[tuple[list[tuple[Path, str]], list[tuple[Path, str]]]]:
    """Create deterministic stratified k-fold splits across both classes."""
    rng = random.Random(seed)
    class_chunks: dict[str, list[list[Path]]] = {}
    for cls_name in EXPECTED_CLASSES:
        files = list(items_by_class[cls_name])
        rng.shuffle(files)
        chunks = [files[i::k] for i in range(k)]
        class_chunks[cls_name] = chunks

    folds: list[tuple[list[tuple[Path, str]], list[tuple[Path, str]]]] = []
    for fold_idx in range(k):
        train_pairs: list[tuple[Path, str]] = []
        val_pairs: list[tuple[Path, str]] = []
        for cls_name in EXPECTED_CLASSES:
            for ci, chunk in enumerate(class_chunks[cls_name]):
                target = val_pairs if ci == fold_idx else train_pairs
                target.extend((p, cls_name) for p in chunk)
        folds.append((train_pairs, val_pairs))
    return folds


def _materialize_fold_dir(
    fold_dir: Path,
    train_pairs: list[tuple[Path, str]],
    val_pairs: list[tuple[Path, str]],
) -> None:
    """Create a clean temporary folder tree with symlinks/copies for a CV fold."""
    if fold_dir.exists():
        shutil.rmtree(fold_dir)
    for split_name, pairs in (("train", train_pairs), ("val", val_pairs)):
        for cls_name in EXPECTED_CLASSES:
            (fold_dir / split_name / cls_name).mkdir(parents=True, exist_ok=True)
        for idx, (src_path, cls_name) in enumerate(pairs):
            dst = fold_dir / split_name / cls_name / f"{idx:04d}__{src_path.name}"
            shutil.copy2(src_path, dst)


def _train_eval_mobilenetv3_fold(
    train_pairs: list[tuple[Path, str]],
    val_pairs: list[tuple[Path, str]],
    epochs: int = 6,
    batch_size: int = 16,
    imgsz: int = 224,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[list[float], float, object]:
    """
    Fine-tune a pretrained PyTorch `MobileNetV3-Small` backbone on one CV fold.

    Returns:
      - validation `prob_lesion` list aligned with `val_pairs`
      - average CPU inference latency (ms/image)
      - trained model (for held-out test evaluation)
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    torch_device = torch.device("cuda:0" if device != "cpu" and torch.cuda.is_available() else "cpu")

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(imgsz, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.35, contrast=0.25, saturation=0.35, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(imgsz * 1.14)),
        transforms.CenterCrop(imgsz),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    class PairDataset(Dataset):
        def __init__(self, pairs: list[tuple[Path, str]], tf):
            self.items = []
            for p, cls_name in pairs:
                with Image.open(p) as im:
                    self.items.append((im.convert("RGB").copy(), 1 if cls_name == "lesion" else 0))
            self.tf = tf

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int):
            img, label = self.items[idx]
            return self.tf(img), label

    train_loader = DataLoader(PairDataset(train_pairs, train_tf), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(PairDataset(val_pairs, val_tf), batch_size=batch_size, shuffle=False)

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 2)
    model = model.to(torch_device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_loss = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(torch_device), yb.to(torch_device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        # Track best checkpoint by validation loss
        model.eval()
        val_loss = 0.0
        val_n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(torch_device), yb.to(torch_device)
                logits = model(xb)
                val_loss += float(criterion(logits, yb).item()) * len(yb)
                val_n += len(yb)
        avg_val_loss = val_loss / max(val_n, 1)
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Measure single-image inference latency & collect validation lesion probabilities
    val_probs: list[float] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for p, _ in val_pairs:
            with Image.open(p) as im:
                tensor = val_tf(im.convert("RGB")).unsqueeze(0).to(torch_device)
            probs = torch.softmax(model(tensor), dim=1)[0]
            val_probs.append(float(probs[1].item()))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(len(val_pairs), 1)
    return val_probs, elapsed_ms, (model, val_tf, torch_device)


def run_rq1_cv_comparison(
    data_dir: Path = DATA_DIR,
    output_dir: Path = RESEARCH_DIR,
    folds: int = 5,
    epochs: int = 6,
    imgsz: int = 224,
    batch: int = 16,
    device: str = "auto",
    seed: int = 42,
) -> dict:
    """
    RQ1: How reliably do transfer-learning backbones distinguish biological skin
    lesions from dirt/makeup under Stratified 5-Fold Cross-Validation, and how
    does `YOLO11n-cls` compare against `MobileNetV3-Small` in accuracy, Lesion
    Recall, F2-Score, ROC-AUC, and CPU latency?
    """
    from ultralytics import YOLO

    resolved_device = get_device(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir = prepare_training_data(data_dir)

    print("\n" + "=" * 76)
    print(f"RQ1: STRATIFIED {folds}-FOLD CV — YOLO11n-cls vs. MobileNetV3-Small")
    print("=" * 76)

    # Pool train + val from EXIF-stripped prepared copy (316 labeled images: 158/158)
    pooled: dict[str, list[Path]] = {cls: [] for cls in EXPECTED_CLASSES}
    for split in ("train", "val"):
        for cls in EXPECTED_CLASSES:
            pooled[cls].extend(iter_images(prepared_dir / split / cls))
    print(
        f"Pooled CV dataset: {sum(len(v) for v in pooled.values())} images "
        f"({', '.join(f'{c}={len(pooled[c])}' for c in EXPECTED_CLASSES)})"
    )

    fold_splits = _make_stratified_folds(pooled, k=folds, seed=seed)
    cv_work_root = output_dir / "cv_folds_tmp"
    yolo_cv_runs = output_dir / "cv_yolo_runs"

    yolo_fold_metrics: list[dict] = []
    mobilenet_fold_metrics: list[dict] = []
    oof_rows: list[dict] = []
    yolo_latencies: list[float] = []
    mobilenet_latencies: list[float] = []

    for fold_idx, (train_pairs, val_pairs) in enumerate(fold_splits, start=1):
        print(f"\n--- Fold {fold_idx}/{folds} (train={len(train_pairs)}, val={len(val_pairs)}) ---")
        fold_dir = cv_work_root / f"fold_{fold_idx}"
        _materialize_fold_dir(fold_dir, train_pairs, val_pairs)

        # 1) Fine-tune YOLO11n-cls on this fold
        yolo_model = YOLO(DEFAULT_BASE_MODEL)
        res = yolo_model.train(
            data=str(fold_dir),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=epochs,
            device=resolved_device,
            cache="ram",
            workers=4,
            seed=seed + fold_idx,
            project=str(yolo_cv_runs),
            name=f"fold_{fold_idx}",
            exist_ok=True,
            hsv_h=0.02,
            hsv_s=0.40,
            hsv_v=0.40,
            degrees=15.0,
            fliplr=0.50,
            flipud=0.50,
            erasing=0.20,
            plots=False,
            verbose=False,
        )
        best_yolo = YOLO(str(Path(res.save_dir) / "weights" / "best.pt"))

        y_true_fold = [1 if cls == "lesion" else 0 for _, cls in val_pairs]
        yolo_probs: list[float] = []
        t0 = time.perf_counter()
        for img_path, _ in val_pairs:
            with Image.open(img_path) as im:
                prob_l, _ = predict_yolo_lesion_prob(best_yolo, im.convert("RGB"), imgsz=imgsz, device=resolved_device)
            yolo_probs.append(prob_l)
        yolo_ms = (time.perf_counter() - t0) * 1000.0 / max(len(val_pairs), 1)
        yolo_latencies.append(yolo_ms)

        ym = compute_binary_metrics(y_true_fold, yolo_probs, threshold=0.50)
        ym["fold"] = fold_idx
        ym["latency_ms"] = round(yolo_ms, 2)
        yolo_fold_metrics.append(ym)

        # 2) Fine-tune MobileNetV3-Small on the exact same fold
        mn_probs, mn_ms, _ = _train_eval_mobilenetv3_fold(
            train_pairs=train_pairs,
            val_pairs=val_pairs,
            epochs=epochs,
            batch_size=batch,
            imgsz=imgsz,
            seed=seed + fold_idx,
            device=resolved_device,
        )
        mobilenet_latencies.append(mn_ms)
        mm = compute_binary_metrics(y_true_fold, mn_probs, threshold=0.50)
        mm["fold"] = fold_idx
        mm["latency_ms"] = round(mn_ms, 2)
        mobilenet_fold_metrics.append(mm)

        print(
            f"  YOLO11n-cls      : Acc={ym['accuracy']*100:.2f}% | Recall={ym['lesion_recall']*100:.2f}% | "
            f"F2={ym['f2']*100:.2f}% | AUC={ym['roc_auc']:.4f} | {yolo_ms:.1f} ms/img"
        )
        print(
            f"  MobileNetV3-Small: Acc={mm['accuracy']*100:.2f}% | Recall={mm['lesion_recall']*100:.2f}% | "
            f"F2={mm['f2']*100:.2f}% | AUC={mm['roc_auc']:.4f} | {mn_ms:.1f} ms/img"
        )

        for (img_path, true_cls), yp, mp in zip(val_pairs, yolo_probs, mn_probs):
            oof_rows.append(
                {
                    "fold": fold_idx,
                    "filename": img_path.name,
                    "true_class": true_cls,
                    "y_true": 1 if true_cls == "lesion" else 0,
                    "yolo11n_prob_lesion": round(yp, 6),
                    "mobilenetv3_prob_lesion": round(mp, 6),
                }
            )

    # Clean up temporary fold copies to save disk space
    if cv_work_root.exists():
        shutil.rmtree(cv_work_root)

    def summarize(fold_list: list[dict], lat_list: list[float]) -> dict:
        keys = ("accuracy", "lesion_recall", "lesion_precision", "specificity", "f1", "f2", "roc_auc", "pr_auc", "ece")
        out = {}
        for k in keys:
            vals = [m[k] for m in fold_list if m[k] is not None]
            out[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            }
        out["latency_ms"] = {
            "mean": round(float(np.mean(lat_list)), 2),
            "std": round(float(np.std(lat_list, ddof=1)) if len(lat_list) > 1 else 0.0, 2),
        }
        return out

    # Also compute pooled Out-of-Fold (OOF) aggregate metrics across all 316 images
    y_all = [r["y_true"] for r in oof_rows]
    yolo_oof_metrics = compute_binary_metrics(y_all, [r["yolo11n_prob_lesion"] for r in oof_rows], threshold=0.50)
    mn_oof_metrics = compute_binary_metrics(y_all, [r["mobilenetv3_prob_lesion"] for r in oof_rows], threshold=0.50)

    summary = {
        "folds": folds,
        "epochs_per_fold": epochs,
        "n_samples": len(oof_rows),
        "yolo11n_cls": {
            "params": 1533666,
            "summary": summarize(yolo_fold_metrics, yolo_latencies),
            "oof_pooled": yolo_oof_metrics,
            "per_fold": yolo_fold_metrics,
        },
        "mobilenetv3_small": {
            "params": 2542856,
            "summary": summarize(mobilenet_fold_metrics, mobilenet_latencies),
            "oof_pooled": mn_oof_metrics,
            "per_fold": mobilenet_fold_metrics,
        },
    }

    # Save JSON, OOF CSV, and summary CSV
    (output_dir / "rq1_cv_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output_dir / "rq1_oof_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(oof_rows[0].keys()))
        writer.writeheader()
        writer.writerows(oof_rows)

    # Generate SVG chart comparing YOLO11n-cls vs MobileNetV3-Small
    metric_keys = ["accuracy", "lesion_recall", "lesion_precision", "f2", "roc_auc"]
    metric_labels = ["Accuracy", "Lesion\nRecall", "Lesion\nPrecision", "F2-Score", "ROC-AUC"]
    ys = summary["yolo11n_cls"]["summary"]
    ms = summary["mobilenetv3_small"]["summary"]
    save_grouped_bar_svg(
        out_path=output_dir / "rq1_model_comparison.svg",
        title=f"RQ1: Stratified {folds}-Fold Cross-Validation (n = {len(oof_rows)})",
        subtitle="Mean ± Std (%) comparing YOLO11n-cls (1.53M params) vs. MobileNetV3-Small (2.54M params)",
        categories=metric_labels,
        series=[
            (
                f"YOLO11n-cls ({ys['latency_ms']['mean']:.1f} ms/img)",
                "#1c7382",
                [ys[k]["mean"] * 100 for k in metric_keys],
                [ys[k]["std"] * 100 for k in metric_keys],
            ),
            (
                f"MobileNetV3-Small ({ms['latency_ms']['mean']:.1f} ms/img)",
                "#d97706",
                [ms[k]["mean"] * 100 for k in metric_keys],
                [ms[k]["std"] * 100 for k in metric_keys],
            ),
        ],
        y_min=80.0,
        y_max=100.0,
        y_label="Score (%)",
    )

    print("\n" + "-" * 76)
    print(f"RQ1 SUMMARY ({folds}-Fold CV Mean ± Std):")
    for label, s in (("YOLO11n-cls      ", ys), ("MobileNetV3-Small", ms)):
        print(
            f"  {label}: Acc={s['accuracy']['mean']*100:.2f}±{s['accuracy']['std']*100:.2f}% | "
            f"Recall={s['lesion_recall']['mean']*100:.2f}±{s['lesion_recall']['std']*100:.2f}% | "
            f"F2={s['f2']['mean']*100:.2f}±{s['f2']['std']*100:.2f}% | "
            f"AUC={s['roc_auc']['mean']:.4f} | Latency={s['latency_ms']['mean']:.1f} ms/img"
        )
    print(f"Saved RQ1 artifacts to: {output_dir}")
    return summary


# =============================================================================
# 10. RESEARCH SUITE — RQ2: CAMERA/DOMAIN BIAS & SHORTCUT-LEARNING STRESS TEST
# =============================================================================

def _perturb_jpeg_downsample(img: Image.Image) -> Image.Image:
    """Force image down to 450px max side and re-encode with JPEG Q=55 (removes HD smartphone cues)."""
    copy = img.copy()
    copy.thumbnail((450, 450), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copy.save(buf, format="JPEG", quality=55)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _perturb_gaussian_blur(img: Image.Image) -> Image.Image:
    """Simulate out-of-focus smartphone photo (Gaussian blur radius=2.5)."""
    return img.filter(ImageFilter.GaussianBlur(radius=2.5))


def _perturb_low_light_warm(img: Image.Image) -> Image.Image:
    """Simulate dim warm indoor lighting (55% brightness + slight red/yellow shift)."""
    dark = ImageEnhance.Brightness(img).enhance(0.55)
    arr = np.asarray(dark, dtype=np.float32)
    arr[..., 0] = np.clip(arr[..., 0] * 1.12, 0, 255)
    arr[..., 2] = np.clip(arr[..., 2] * 0.85, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def _perturb_grayscale(img: Image.Image) -> Image.Image:
    """Remove all chromatic color information to isolate reliance on texture, pores & edges."""
    return img.convert("L").convert("RGB")


def _perturb_center_crop_60(img: Image.Image) -> Image.Image:
    """Tight 60% center crop to remove dermatoscope vignette/corners and smartphone background."""
    w, h = img.size
    cw, ch = int(w * 0.60), int(h * 0.60)
    left = (w - cw) // 2
    top = (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


PERTURBATIONS: list[tuple[str, str, Callable[[Image.Image], Image.Image]]] = [
    ("clean", "Clean\n(Baseline)", lambda im: im),
    ("jpeg_downsample", "450px +\nJPEG Q55", _perturb_jpeg_downsample),
    ("gaussian_blur", "Out-of-Focus\nBlur (r=2.5)", _perturb_gaussian_blur),
    ("low_light_warm", "Dim Warm\nLighting", _perturb_low_light_warm),
    ("grayscale", "Grayscale\n(No Color)", _perturb_grayscale),
    ("center_crop_60", "60% Center\nCrop", _perturb_center_crop_60),
]


def _prepare_harmonized_training_data(
    source_data_dir: Path = DATA_DIR,
    harmonized_dir: Path = RUNS_DIR / "prepared_harmonized",
    seed: int = 42,
) -> Path:
    """
    Create a domain-harmonized training copy aimed at reducing camera shortcuts:
      - Standardizes both classes to 384px max side
      - Applies center-biased 85% crop (strips dermatoscope black corners)
      - Re-encodes both classes at randomized JPEG quality (55-85) to equalize compression artifacts
    """
    rng = random.Random(seed)
    if harmonized_dir.exists():
        shutil.rmtree(harmonized_dir)

    for split in ("train", "val"):
        for cls_name in EXPECTED_CLASSES:
            dst_dir = harmonized_dir / split / cls_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src_img in iter_images(source_data_dir / split / cls_name):
                with Image.open(src_img) as raw_img:
                    img = ImageOps.exif_transpose(raw_img).convert("RGB")
                # Remove outer 7.5% border to suppress dermatoscope corners & frame cues
                w, h = img.size
                dx, dy = int(w * 0.075), int(h * 0.075)
                img = img.crop((dx, dy, w - dx, h - dy))
                img.thumbnail((384, 384), Image.Resampling.LANCZOS)
                q = rng.randint(55, 85) if split == "train" else 75
                ext_tag = src_img.suffix.lstrip(".").lower()
                dst_img = dst_dir / f"{src_img.stem}__{ext_tag}.jpg"
                img.save(dst_img, format="JPEG", quality=q)

    return harmonized_dir


def run_rq2_bias_stress_test(
    standard_weights: Path = default_weights_path(DEFAULT_RUN_NAME),
    data_dir: Path = DATA_DIR,
    output_dir: Path = RESEARCH_DIR,
    epochs: int = 10,
    imgsz: int = 224,
    batch: int = 16,
    device: str = "auto",
    seed: int = 42,
    skip_harmonized_train: bool = False,
) -> dict:
    """
    RQ2: To what extent does `YOLO11n-cls` rely on camera/resolution/framing shortcuts
    (ISIC dermatoscope vs. smartphone) rather than skin/surface texture, and does
    domain-harmonized training improve robustness under distribution shifts?
    """
    from ultralytics import YOLO

    resolved_device = get_device(device)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 76)
    print("RQ2: CAMERA / DOMAIN BIAS & SHORTCUT-LEARNING STRESS TEST")
    print("=" * 76)

    # Ensure standard weights exist
    if not standard_weights.exists():
        print("Standard weights not found — training standard YOLO11n-cls first...")
        standard_weights = train_model(data_dir=data_dir, device=resolved_device, seed=seed)

    # Train (or reuse) domain-harmonized YOLO11n-cls model
    harmonized_weights = default_weights_path(HARMONIZED_RUN_NAME)
    if not (skip_harmonized_train and harmonized_weights.exists()):
        print("\nPreparing domain-harmonized training set (border crop + equalized JPEG compression)...")
        harm_dir = _prepare_harmonized_training_data(data_dir, seed=seed)
        print("Fine-tuning domain-harmonized YOLO11n-cls...")
        harm_model = YOLO(DEFAULT_BASE_MODEL)
        res = harm_model.train(
            data=str(harm_dir),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=5,
            device=resolved_device,
            cache="ram",
            workers=4,
            seed=seed,
            project=str(RUNS_DIR / "classify"),
            name=HARMONIZED_RUN_NAME,
            exist_ok=True,
            hsv_h=0.04,
            hsv_s=0.55,
            hsv_v=0.50,
            degrees=25.0,
            fliplr=0.50,
            flipud=0.50,
            erasing=0.25,
            plots=True,
            verbose=False,
        )
        harmonized_weights = Path(res.save_dir) / "weights" / "best.pt"

    std_model = load_yolo_model(standard_weights)
    harm_model = load_yolo_model(harmonized_weights)

    # Load held-out test set (58 images: 38 ISIC lesion, 20 IMG dirt_makeup)
    test_items: list[tuple[Path, int]] = []
    for p in iter_images(data_dir / "test"):
        gt = infer_ground_truth_from_filename(p)
        if gt is not None:
            test_items.append((p, 1 if gt == "lesion" else 0))

    print(
        f"\nEvaluating Standard vs. Domain-Harmonized YOLO11n-cls on held-out test set "
        f"(n={len(test_items)}: {sum(y for _, y in test_items)} lesion, "
        f"{sum(1 - y for _, y in test_items)} dirt_makeup)"
    )

    # Pre-load clean EXIF-corrected test images once
    clean_cache: list[tuple[Path, int, Image.Image]] = []
    for p, y in test_items:
        with Image.open(p) as raw_img:
            clean_cache.append((p, y, ImageOps.exif_transpose(raw_img).convert("RGB")))

    results_by_condition: dict[str, dict] = {}
    csv_rows: list[dict] = []

    for cond_key, cond_label, transform_fn in PERTURBATIONS:
        y_true = [y for _, y, _ in clean_cache]
        std_probs: list[float] = []
        harm_probs: list[float] = []

        for _, _, clean_img in clean_cache:
            perturbed = transform_fn(clean_img)
            ps, _ = predict_yolo_lesion_prob(std_model, perturbed, imgsz=imgsz, device=resolved_device)
            ph, _ = predict_yolo_lesion_prob(harm_model, perturbed, imgsz=imgsz, device=resolved_device)
            std_probs.append(ps)
            harm_probs.append(ph)

        std_m = compute_binary_metrics(y_true, std_probs, threshold=0.50)
        harm_m = compute_binary_metrics(y_true, harm_probs, threshold=0.50)
        results_by_condition[cond_key] = {
            "label": cond_label.replace("\n", " "),
            "standard": std_m,
            "harmonized": harm_m,
        }

        for model_tag, m in (("standard_yolo11n", std_m), ("harmonized_yolo11n", harm_m)):
            csv_rows.append(
                {
                    "condition": cond_key,
                    "model": model_tag,
                    "accuracy": m["accuracy"],
                    "lesion_recall": m["lesion_recall"],
                    "specificity": m["specificity"],
                    "f2": m["f2"],
                    "roc_auc": m["roc_auc"],
                    "fn": m["fn"],
                    "fp": m["fp"],
                    "mean_confidence": m["mean_confidence"],
                }
            )

        print(
            f"  {cond_key:<16} | Std: Acc={std_m['accuracy']*100:5.1f}% Recall={std_m['lesion_recall']*100:5.1f}% "
            f"F2={std_m['f2']*100:5.1f}% (FN={std_m['fn']}, FP={std_m['fp']}) "
            f"|| Harm: Acc={harm_m['accuracy']*100:5.1f}% Recall={harm_m['lesion_recall']*100:5.1f}% "
            f"F2={harm_m['f2']*100:5.1f}% (FN={harm_m['fn']}, FP={harm_m['fp']})"
        )

    # Also compute subgroup check on clean test + val (IMG vs WhatsApp vs ISIC)
    payload = {
        "n_test": len(test_items),
        "standard_weights": str(standard_weights.relative_to(PROJECT_ROOT)),
        "harmonized_weights": str(harmonized_weights.relative_to(PROJECT_ROOT)),
        "conditions": results_by_condition,
    }
    (output_dir / "rq2_bias_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (output_dir / "rq2_bias_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Generate SVG chart comparing Lesion Recall & F2 under perturbations
    save_grouped_bar_svg(
        out_path=output_dir / "rq2_domain_bias.svg",
        title="RQ2: Robustness Under Domain & Camera-Shortcut Perturbations (Held-Out Test, n = 58)",
        subtitle="F2-Score (%) comparing Standard YOLO11n-cls vs. Domain-Harmonized YOLO11n-cls across 6 stress tests",
        categories=[lbl for _, lbl, _ in PERTURBATIONS],
        series=[
            (
                "Standard YOLO11n-cls (F2-Score)",
                "#1c7382",
                [results_by_condition[k]["standard"]["f2"] * 100 for k, _, _ in PERTURBATIONS],
                None,
            ),
            (
                "Domain-Harmonized YOLO11n-cls (F2-Score)",
                "#7c3aed",
                [results_by_condition[k]["harmonized"]["f2"] * 100 for k, _, _ in PERTURBATIONS],
                None,
            ),
        ],
        y_min=0.0,
        y_max=100.0,
        y_label="F2-Score (%)",
    )
    print(f"\nSaved RQ2 artifacts to: {output_dir}")
    return payload


# =============================================================================
# 11. RESEARCH SUITE — RQ3: ASYMMETRIC ERROR COSTS & THRESHOLD OPTIMIZATION
# =============================================================================

def run_rq3_threshold_calibration(
    weights: Path = default_weights_path(DEFAULT_RUN_NAME),
    data_dir: Path = DATA_DIR,
    output_dir: Path = RESEARCH_DIR,
    imgsz: int = 224,
    device: str = "auto",
) -> dict:
    """
    RQ3: Because missing an actual skin lesion (False Negative) carries much higher
    risk than flagging dirt/makeup (False Positive), how does decision-threshold
    tuning on P(lesion) trade off FNR vs. FPR, and how well calibrated are the
    model's confidence scores?
    """
    resolved_device = get_device(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = load_yolo_model(weights)

    print("\n" + "=" * 76)
    print("RQ3: ASYMMETRIC ERROR COSTS, CALIBRATION (ECE) & THRESHOLD OPTIMIZATION")
    print("=" * 76)

    # Collect predictions on held-out test set (58 images: 38 lesion, 20 dirt_makeup)
    test_records: list[dict] = []
    for img_path in iter_images(data_dir / "test"):
        gt = infer_ground_truth_from_filename(img_path)
        if gt is None:
            continue
        with Image.open(img_path) as raw_img:
            clean_img = ImageOps.exif_transpose(raw_img).convert("RGB")
        prob_l, prob_d = predict_yolo_lesion_prob(model, clean_img, imgsz=imgsz, device=resolved_device)
        test_records.append(
            {
                "filename": img_path.name,
                "source_group": infer_source_group(img_path),
                "true_class": gt,
                "y_true": 1 if gt == "lesion" else 0,
                "prob_lesion": round(prob_l, 6),
                "prob_dirt_makeup": round(prob_d, 6),
            }
        )

    y_true = np.array([r["y_true"] for r in test_records], dtype=int)
    y_prob = np.array([r["prob_lesion"] for r in test_records], dtype=float)

    thresholds = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 .. 0.95
    sweep: list[dict] = []
    for tau in thresholds:
        sweep.append(compute_binary_metrics(y_true, y_prob, threshold=tau))

    # Select optimal safety threshold minimizing Asymmetric Risk Cost (5*FN + 1*FP),
    # breaking ties by highest F2-Score, then closest to 0.35.
    best_safety = min(
        sweep,
        key=lambda m: (m["risk_cost"], -m["f2"], abs(m["threshold"] - 0.35)),
    )
    default_row = next(m for m in sweep if abs(m["threshold"] - 0.50) < 1e-6)

    # Expected Calibration Error (ECE) & reliability bins
    ece, cal_bins = compute_ece(y_true, y_prob, n_bins=5)

    # Inspect individual edge cases (any error or confidence < 0.90 at default threshold)
    edge_cases = [
        r for r in test_records
        if (r["prob_lesion"] >= 0.50) != (r["y_true"] == 1)
        or max(r["prob_lesion"], r["prob_dirt_makeup"]) < 0.90
    ]

    # Optionally include OOF 5-fold CV threshold sweep if RQ1 was already run
    oof_sweep: list[dict] | None = None
    oof_csv = output_dir / "rq1_oof_predictions.csv"
    if oof_csv.exists():
        with oof_csv.open("r", encoding="utf-8") as f:
            oof_data = list(csv.DictReader(f))
        oof_yt = np.array([int(r["y_true"]) for r in oof_data], dtype=int)
        oof_yp = np.array([float(r["yolo11n_prob_lesion"]) for r in oof_data], dtype=float)
        oof_sweep = [compute_binary_metrics(oof_yt, oof_yp, threshold=tau) for tau in thresholds]

    payload = {
        "weights": str(weights.relative_to(PROJECT_ROOT)),
        "n_test": len(test_records),
        "fn_risk_weight": FN_RISK_WEIGHT,
        "fp_risk_weight": FP_RISK_WEIGHT,
        "default_threshold_0_50": default_row,
        "optimal_safety_threshold": best_safety,
        "calibration_ece": round(ece, 4),
        "calibration_bins": cal_bins,
        "edge_cases": edge_cases,
        "test_sweep": sweep,
        "oof_cv_sweep": oof_sweep,
    }

    (output_dir / "rq3_threshold_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (output_dir / "rq3_threshold_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep[0].keys()))
        writer.writeheader()
        writer.writerows(sweep)

    save_threshold_curve_svg(
        out_path=output_dir / "rq3_threshold_tradeoff.svg",
        title="RQ3: Clinical Safety Trade-Off Across Decision Thresholds (Held-Out Test, n = 58)",
        subtitle=f"Optimizing Asymmetric Risk (5×FN + 1×FP) — ECE = {ece:.4f}, Best Safety τ = {best_safety['threshold']:.2f}",
        thresholds=thresholds,
        curves=[
            ("Lesion Recall (Sensitivity)", "#1c7382", [m["lesion_recall"] * 100 for m in sweep]),
            ("Lesion Precision", "#2563eb", [m["lesion_precision"] * 100 for m in sweep]),
            ("F2-Score", "#7c3aed", [m["f2"] * 100 for m in sweep]),
            ("False Negative Rate (FNR)", "#dc2626", [m["fnr"] * 100 for m in sweep]),
            ("False Positive Rate (FPR)", "#d97706", [m["fpr"] * 100 for m in sweep]),
        ],
        highlight_threshold=best_safety["threshold"],
    )

    print(
        f"\nDefault τ=0.50 : Recall={default_row['lesion_recall']*100:.2f}% | Precision={default_row['lesion_precision']*100:.2f}% | "
        f"F2={default_row['f2']*100:.2f}% | FN={default_row['fn']}, FP={default_row['fp']} | Risk Cost={default_row['risk_cost']:.1f}"
    )
    print(
        f"Optimal τ={best_safety['threshold']:.2f} : Recall={best_safety['lesion_recall']*100:.2f}% | Precision={best_safety['lesion_precision']*100:.2f}% | "
        f"F2={best_safety['f2']*100:.2f}% | FN={best_safety['fn']}, FP={best_safety['fp']} | Risk Cost={best_safety['risk_cost']:.1f}"
    )
    print(f"Calibration ECE: {ece:.4f}")
    if edge_cases:
        print("\nEdge Cases / Errors on Held-Out Test Set:")
        for ec in edge_cases:
            print(
                f"  * {ec['filename']:<18} true={ec['true_class']:<11} "
                f"P(lesion)={ec['prob_lesion']*100:5.2f}% | P(dirt)={ec['prob_dirt_makeup']*100:5.2f}%"
            )
    print(f"\nSaved RQ3 artifacts to: {output_dir}")
    return payload


def run_all_research(
    data_dir: Path = DATA_DIR,
    output_dir: Path = RESEARCH_DIR,
    folds: int = 5,
    cv_epochs: int = 6,
    rq2_epochs: int = 10,
    imgsz: int = 224,
    batch: int = 16,
    device: str = "auto",
    export_docs: bool = True,
) -> None:
    """Run RQ1 -> RQ2 -> RQ3 in sequence and optionally copy SVG charts to `docs/`."""
    run_rq1_cv_comparison(
        data_dir=data_dir,
        output_dir=output_dir,
        folds=folds,
        epochs=cv_epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
    )
    run_rq2_bias_stress_test(
        data_dir=data_dir,
        output_dir=output_dir,
        epochs=rq2_epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
    )
    run_rq3_threshold_calibration(
        data_dir=data_dir,
        output_dir=output_dir,
        imgsz=imgsz,
        device=device,
    )

    if export_docs:
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        for svg_name in (
            "rq1_model_comparison.svg",
            "rq2_domain_bias.svg",
            "rq3_threshold_tradeoff.svg",
        ):
            src = output_dir / svg_name
            if src.exists():
                shutil.copy2(src, DOCS_DIR / svg_name)
        print(f"\nExported research SVG charts to: {DOCS_DIR}")


# =============================================================================
# 12. CLI ENTRYPOINT & FULL PIPELINE ORCHESTRATION
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    """Define CLI subcommands for every stage of the SpotCheck AI workflow."""
    parser = argparse.ArgumentParser(
        description="SpotCheck AI — YOLO11 Skin Lesions vs. Dirt & Makeup Pipeline + Research Suite",
    )
    subparsers = parser.add_subparsers(dest="command")

    def add_common_data_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data", type=Path, default=DATA_DIR, help="Path to dataset folder")
        p.add_argument("--imgsz", type=int, default=224, help="Input image size")
        p.add_argument("--device", type=str, default="auto", help="Device: 'auto', 'cpu', or '0'")

    # Step 1: check
    p_check = subparsers.add_parser("check", help="Step 1: Audit dataset folders, subgroups & EXIF privacy")
    p_check.add_argument("--data", type=Path, default=DATA_DIR, help="Path to dataset folder")

    # Step 2: train
    p_train = subparsers.add_parser("train", help="Step 2: Fine-tune yolo11n-cls.pt")
    add_common_data_args(p_train)
    p_train.add_argument("--model", type=str, default=DEFAULT_BASE_MODEL, help="Base YOLO11 cls model")
    p_train.add_argument("--run-name", type=str, default=DEFAULT_RUN_NAME, help="Training run folder name")
    p_train.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    p_train.add_argument("--batch", type=int, default=16, help="Batch size")
    p_train.add_argument("--patience", type=int, default=6, help="Early stopping patience (epochs)")
    p_train.add_argument("--workers", type=int, default=4, help="Dataloader worker threads")
    p_train.add_argument("--no-cache", action="store_true", help="Disable RAM image caching")
    p_train.add_argument("--no-resize", action="store_true", help="Train on raw unresized images")

    # Step 3: eval
    p_eval = subparsers.add_parser("eval", help="Step 3: Validate model with clinical metrics & error cases")
    add_common_data_args(p_eval)
    p_eval.add_argument("--weights", type=Path, default=default_weights_path(), help="Path to best.pt")
    p_eval.add_argument("--lesion-threshold", type=float, default=0.50, help="Decision threshold on P(lesion)")

    # Step 4: predict
    p_pred = subparsers.add_parser("predict", help="Step 4: Run blind test prediction on data/test/")
    p_pred.add_argument("--weights", type=Path, default=default_weights_path(), help="Path to best.pt")
    p_pred.add_argument("--source", type=Path, default=DATA_DIR / "test", help="Image file or folder")
    p_pred.add_argument("--output", type=Path, default=RUNS_DIR / "blind_test", help="Output folder")
    p_pred.add_argument("--imgsz", type=int, default=224, help="Inference image size")
    p_pred.add_argument("--device", type=str, default="auto", help="Device: 'auto', 'cpu', or '0'")
    p_pred.add_argument("--lesion-threshold", type=float, default=0.50, help="Decision threshold on P(lesion)")

    # Step 5: demo
    p_demo = subparsers.add_parser("demo", help="Step 5: Launch interactive Gradio upload demo")
    p_demo.add_argument("--weights", type=Path, default=default_weights_path(), help="Path to best.pt")
    p_demo.add_argument("--imgsz", type=int, default=224, help="Inference image size")
    p_demo.add_argument("--device", type=str, default="auto", help="Device: 'auto', 'cpu', or '0'")
    p_demo.add_argument("--port", type=int, default=7860, help="Local web server port")
    p_demo.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    p_demo.add_argument("--lesion-threshold", type=float, default=0.50, help="Default safety threshold on P(lesion)")

    # RQ1
    p_rq1 = subparsers.add_parser("rq1", help="RQ1: Stratified 5-Fold CV (YOLO11n-cls vs. MobileNetV3-Small)")
    add_common_data_args(p_rq1)
    p_rq1.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    p_rq1.add_argument("--epochs", type=int, default=6, help="Epochs per fold")
    p_rq1.add_argument("--batch", type=int, default=16, help="Batch size")
    p_rq1.add_argument("--output", type=Path, default=RESEARCH_DIR, help="Output folder for RQ1 artifacts")

    # RQ2
    p_rq2 = subparsers.add_parser("rq2", help="RQ2: Camera/Domain Bias Stress Test & Harmonized Retraining")
    add_common_data_args(p_rq2)
    p_rq2.add_argument("--weights", type=Path, default=default_weights_path(), help="Standard model weights")
    p_rq2.add_argument("--epochs", type=int, default=10, help="Epochs for domain-harmonized YOLO11n-cls")
    p_rq2.add_argument("--batch", type=int, default=16, help="Batch size")
    p_rq2.add_argument("--output", type=Path, default=RESEARCH_DIR, help="Output folder for RQ2 artifacts")
    p_rq2.add_argument("--skip-train", action="store_true", help="Reuse existing harmonized weights if present")

    # RQ3
    p_rq3 = subparsers.add_parser("rq3", help="RQ3: Asymmetric Error Costs, ECE Calibration & Threshold Tuning")
    add_common_data_args(p_rq3)
    p_rq3.add_argument("--weights", type=Path, default=default_weights_path(), help="Trained model weights")
    p_rq3.add_argument("--output", type=Path, default=RESEARCH_DIR, help="Output folder for RQ3 artifacts")

    # research (RQ1 -> RQ2 -> RQ3)
    p_res = subparsers.add_parser("research", help="Run all 3 Research Questions (rq1 -> rq2 -> rq3)")
    add_common_data_args(p_res)
    p_res.add_argument("--folds", type=int, default=5, help="Number of CV folds for RQ1")
    p_res.add_argument("--cv-epochs", type=int, default=6, help="Epochs per fold for RQ1")
    p_res.add_argument("--rq2-epochs", type=int, default=10, help="Epochs for RQ2 harmonized model")
    p_res.add_argument("--batch", type=int, default=16, help="Batch size")
    p_res.add_argument("--output", type=Path, default=RESEARCH_DIR, help="Output folder")
    p_res.add_argument("--no-export-docs", action="store_true", help="Do not copy SVG charts to docs/")

    # all (Steps 1 -> 4)
    p_all = subparsers.add_parser("all", help="Run Steps 1-4: check -> train -> eval -> predict")
    add_common_data_args(p_all)
    p_all.add_argument("--model", type=str, default=DEFAULT_BASE_MODEL, help="Base YOLO11 cls model")
    p_all.add_argument("--run-name", type=str, default=DEFAULT_RUN_NAME, help="Training run folder name")
    p_all.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    p_all.add_argument("--batch", type=int, default=16, help="Batch size")
    p_all.add_argument("--patience", type=int, default=6, help="Early stopping patience")
    p_all.add_argument("--workers", type=int, default=4, help="Dataloader worker threads")
    p_all.add_argument("--no-cache", action="store_true", help="Disable RAM image caching")
    p_all.add_argument("--no-resize", action="store_true", help="Train on raw unresized images")
    p_all.add_argument("--lesion-threshold", type=float, default=0.50, help="Decision threshold on P(lesion)")
    p_all.add_argument("--launch-demo", action="store_true", help="Also launch Gradio demo after predict")

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    command = args.command or "all"
    if args.command is None:
        args = parser.parse_args(["all"])

    if command == "check":
        check_dataset(data_dir=args.data)

    elif command == "train":
        train_model(
            data_dir=args.data,
            base_model=args.model,
            run_name=args.run_name,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            device=args.device,
            cache=not args.no_cache,
            workers=args.workers,
            pre_resize=not args.no_resize,
        )

    elif command == "eval":
        evaluate_model(
            weights=args.weights,
            data_dir=args.data,
            imgsz=args.imgsz,
            device=args.device,
            lesion_threshold=args.lesion_threshold,
        )

    elif command == "predict":
        predict_blind_test(
            weights=args.weights,
            source=args.source,
            output_dir=args.output,
            imgsz=args.imgsz,
            device=args.device,
            lesion_threshold=args.lesion_threshold,
        )

    elif command == "demo":
        launch_demo(
            weights=args.weights,
            imgsz=args.imgsz,
            device=args.device,
            port=args.port,
            share=args.share,
            lesion_threshold=args.lesion_threshold,
        )

    elif command == "rq1":
        run_rq1_cv_comparison(
            data_dir=args.data,
            output_dir=args.output,
            folds=args.folds,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
        )

    elif command == "rq2":
        run_rq2_bias_stress_test(
            standard_weights=args.weights,
            data_dir=args.data,
            output_dir=args.output,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            skip_harmonized_train=args.skip_train,
        )

    elif command == "rq3":
        run_rq3_threshold_calibration(
            weights=args.weights,
            data_dir=args.data,
            output_dir=args.output,
            imgsz=args.imgsz,
            device=args.device,
        )

    elif command == "research":
        run_all_research(
            data_dir=args.data,
            output_dir=args.output,
            folds=args.folds,
            cv_epochs=args.cv_epochs,
            rq2_epochs=args.rq2_epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            export_docs=not args.no_export_docs,
        )

    elif command == "all":
        ok = check_dataset(data_dir=args.data)
        if not ok:
            print("\n[WARNING] Dataset audit flagged issues above; continuing anyway...")

        best_weights = train_model(
            data_dir=args.data,
            base_model=args.model,
            run_name=args.run_name,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            device=args.device,
            cache=not args.no_cache,
            workers=args.workers,
            pre_resize=not args.no_resize,
        )
        evaluate_model(
            weights=best_weights,
            data_dir=args.data,
            imgsz=args.imgsz,
            device=args.device,
            lesion_threshold=args.lesion_threshold,
        )
        predict_blind_test(
            weights=best_weights,
            source=args.data / "test",
            output_dir=RUNS_DIR / "blind_test",
            imgsz=args.imgsz,
            device=args.device,
            lesion_threshold=args.lesion_threshold,
        )
        print("\n" + "=" * 76)
        print("PIPELINE FINISHED! Next steps:")
        print(f"    python main.py demo --weights {best_weights.relative_to(PROJECT_ROOT)}")
        print("    python main.py research   # Run RQ1 (5-Fold CV), RQ2 (Bias), RQ3 (Threshold)")
        print("=" * 76)

        if args.launch_demo:
            launch_demo(
                weights=best_weights,
                imgsz=args.imgsz,
                device=args.device,
                lesion_threshold=args.lesion_threshold,
            )


if __name__ == "__main__":
    main()
