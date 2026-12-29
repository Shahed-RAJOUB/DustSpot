"""
SpotCheck AI — Skin Lesions vs. Dirt & Makeup Classifier (YOLO11)
=================================================================

End-to-end computer vision pipeline built with Python and Ultralytics YOLO11
(`yolo11n-cls.pt`) to distinguish actual skin lesions from everyday surface
dirt, makeup, ink, and smudges.

Dataset layout expected under `data/`:
    data/
    ├── train/
    │   ├── lesion/
    │   └── dirt_makeup/
    ├── val/
    │   ├── lesion/
    │   └── dirt_makeup/
    └── test/                # Unsorted blind-test folder

Usage (from terminal or PyCharm):
    python main.py check     # Step 1: Audit dataset images, counts, and resolutions
    python main.py train     # Step 2: Fine-tune pretrained yolo11n-cls.pt on train/val
    python main.py eval      # Step 3: Evaluate on val/ and save misclassified images
    python main.py predict   # Step 4: Run blind prediction on data/test/ + save labeled copies
    python main.py demo      # Step 5: Launch interactive Gradio upload demo
    python main.py all       # Run Steps 1 -> 4 in sequence (default when run with no args)

Medical Disclaimer:
    SpotCheck AI is an educational demonstration project and NOT a medical device.
    An AI prediction never replaces a professional dermatologist's diagnosis.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont, ImageOps


# =============================================================================
# 1. PROJECT CONFIGURATION & CONSTANTS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"
PREPARED_DATA_DIR = RUNS_DIR / "prepared_data"

# Pretrained YOLO11 nano image-classification backbone (fast on CPU & laptop hardware)
DEFAULT_BASE_MODEL = "yolo11n-cls.pt"
DEFAULT_RUN_NAME = "spotcheck"

# Expected class folder names and their human-friendly presentation verdicts
EXPECTED_CLASSES = ("dirt_makeup", "lesion")
VERDICT_MAP = {
    "lesion": "Actual Skin Lesion!",
    "dirt_makeup": "Dirt / Makeup!",
}

# Banner colors (R, G, B) used when drawing labels onto blind-test review images
VERDICT_COLORS = {
    "lesion": (180, 45, 45),       # Crimson banner for skin lesion
    "dirt_makeup": (28, 115, 130), # Teal banner for dirt / makeup
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

MEDICAL_DISCLAIMER = (
    "Medical Disclaimer: SpotCheck AI is an educational demonstration project "
    "and not a medical device. An AI prediction never replaces a professional "
    "diagnosis — any unclear, new, or changing skin spot should always be "
    "evaluated by a dermatologist."
)


# =============================================================================
# 2. SHARED UTILITY HELPERS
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
    lightweight and consistent, while respecting EXIF camera orientation.
    """
    with Image.open(src_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")

    # Downscale huge phone images (e.g. 5712x4284) for crisp, fast visual review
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


def prepare_training_data(
    source_data_dir: Path = DATA_DIR,
    prepared_dir: Path = PREPARED_DATA_DIR,
    max_side: int = 384,
) -> Path:
    """
    Maintain an exact 1-to-1, EXIF-normalized resized copy of `train/` and `val/`.

    Why this matters:
      - Raw smartphone photos (e.g. 5712x4284, ~24 MP) slow down CPU training heavily
        if decoded and resized on the fly every epoch.
      - Capping the longest side to `max_side=384` keeps ample detail for `imgsz=224`,
        speeds up CPU epochs ~3-4x, and leaves your original `data/` folder untouched.
      - Automatically removes stale files whenever photos are deleted from `data/`
        and invalidates Ultralytics `.cache` files if anything changed, so train/val
        counts always match `data/` 1-to-1.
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

            # Build collision-free destination filenames (e.g. photo__jpeg.jpg vs photo__jpg.jpg)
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
                img.save(dst_img, format="JPEG", quality=92)
                converted += 1
                split_changed = True

            # Remove any stale files left behind after deletions in `data/`
            for existing in dst_cls_dir.iterdir():
                if existing.is_file() and existing not in expected_files:
                    existing.unlink()
                    removed += 1
                    split_changed = True

        # Invalidate Ultralytics cache for this split if files were added/updated/deleted
        cache_file = prepared_dir / f"{split}.cache"
        if split_changed and cache_file.exists():
            cache_file.unlink()

    print(
        f"Prepared training copy in {prepared_dir} "
        f"(max_side={max_side}px | resized={converted}, cached={reused}, removed_stale={removed})"
    )
    return prepared_dir


# =============================================================================
# 3. STEP 1 — DATA AUDIT (Check folders, integrity, class balance, resolution)
# =============================================================================

def _inspect_image_list(paths: Iterable[Path]) -> dict:
    """Verify images can be opened and collect size + extension statistics."""
    corrupted: list[Path] = []
    extensions: Counter[str] = Counter()
    widths: list[int] = []
    heights: list[int] = []

    for img_path in paths:
        extensions[img_path.suffix.lower()] += 1
        try:
            with Image.open(img_path) as img:
                img.verify()
            with Image.open(img_path) as img:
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
      - Resolution & format differences (helpful for spotting camera bias)
    """
    print("\n" + "=" * 72)
    print("STEP 1: DATASET AUDIT")
    print("=" * 72)
    print(f"Dataset directory: {data_dir}")

    all_ok = True
    split_totals: dict[str, int] = {}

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
            print(
                f"  - {cls_name:<12}: {stats['valid']:>3} valid images "
                f"| ext={stats['extensions']} "
                f"| res={stats['min_res'][0]}x{stats['min_res'][1]} .. "
                f"{stats['max_res'][0]}x{stats['max_res'][1]}"
            )
            if stats["corrupted"]:
                all_ok = False
                print(f"    [WARNING] {len(stats['corrupted'])} corrupted file(s):")
                for bad in stats["corrupted"]:
                    print(f"      * {bad}")

        split_totals[split] = split_count

    # Summarize train / val ratio
    train_n = split_totals.get("train", 0)
    val_n = split_totals.get("val", 0)
    if train_n + val_n > 0:
        train_pct = 100.0 * train_n / (train_n + val_n)
        val_pct = 100.0 * val_n / (train_n + val_n)
        print(
            f"\nTrain / Val Split : {train_n} / {val_n} "
            f"({train_pct:.1f}% / {val_pct:.1f}%)"
        )

    # Check unsorted blind-test folder
    test_dir = data_dir / "test"
    print("\n[TEST (Unsorted Blind Prediction Folder)]")
    if test_dir.exists():
        test_stats = _inspect_image_list(iter_images(test_dir))
        print(
            f"  - test        : {test_stats['valid']:>3} valid images "
            f"| ext={test_stats['extensions']} "
            f"| res={test_stats['min_res'][0]}x{test_stats['min_res'][1]} .. "
            f"{test_stats['max_res'][0]}x{test_stats['max_res'][1]}"
        )
        if test_stats["corrupted"]:
            all_ok = False
            print(f"    [WARNING] {len(test_stats['corrupted'])} corrupted file(s) in test/")
    else:
        print(f"  [WARNING] Blind test folder not found at: {test_dir}")

    print(
        "\nNote (Camera Bias Check): Ensure lighting, framing, and camera styles "
        "are kept in mind when testing on brand-new real-world smartphone photos."
    )
    return all_ok


# =============================================================================
# 4. STEP 2 — TRAINING (Transfer Learning with Pretrained YOLO11-cls)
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
) -> Path:
    """
    Fine-tune a pretrained YOLO11 classification backbone (`yolo11n-cls.pt`).

    Ultralytics automatically reads `train/<class>` and `val/<class>`,
    applies transfer learning from ImageNet weights, and saves:
      - `weights/best.pt`  (best validation checkpoint)
      - `weights/last.pt`  (final epoch checkpoint)
      - training loss/accuracy curves (`results.png`, `results.csv`)
      - validation confusion matrix (`confusion_matrix.png`)
    """
    from ultralytics import YOLO

    resolved_device = get_device(device)

    print("\n" + "=" * 72)
    print("STEP 2: FINE-TUNING YOLO11 CLASSIFICATION MODEL")
    print("=" * 72)

    # Optionally maintain a resized working copy so 24MP smartphone JPEGs train fast on CPU
    train_data_dir = prepare_training_data(data_dir) if pre_resize else data_dir

    print(f"Base model : {base_model}")
    print(f"Train data : {train_data_dir}")
    print(f"Device     : {resolved_device}")
    print(
        f"Hyperparams: epochs={epochs}, imgsz={imgsz}, batch={batch}, "
        f"patience={patience}, cache={cache}"
    )

    # Load pretrained YOLO11 classification weights (auto-downloads if not cached locally)
    model = YOLO(base_model)

    # Train with lighting/color & geometric augmentations to reduce camera/background bias
    results = model.train(
        data=str(train_data_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        device=resolved_device,
        cache="ram" if cache else False,  # Caches images in RAM for fast CPU epochs
        workers=workers,
        seed=seed,
        project=str(RUNS_DIR / "classify"),
        name=run_name,
        exist_ok=True,
        # Augmentations targeting lighting, skin tone variation, and orientation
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
# 5. STEP 3 — VALIDATION & ERROR ANALYSIS (Metrics + Misclassified Samples)
# =============================================================================

def evaluate_model(
    weights: Path,
    data_dir: Path = DATA_DIR,
    imgsz: int = 224,
    device: str = "auto",
) -> dict:
    """
    Evaluate the fine-tuned model on `data/val/` and inspect failure cases.

    Computes:
      - Overall Top-1 validation accuracy
      - Confusion matrix and per-class precision / recall / F1 score
      - Saves annotated copies of any misclassified validation images to
        `<run_dir>/misclassified/` for Week 4 error analysis
    """
    resolved_device = get_device(device)
    model = load_yolo_model(weights)

    print("\n" + "=" * 72)
    print("STEP 3: VALIDATION & ERROR ANALYSIS")
    print("=" * 72)
    print(f"Weights: {weights}")
    print(f"Device : {resolved_device}")

    # Run official Ultralytics validation pass (generates updated confusion matrix plots)
    val_source = PREPARED_DATA_DIR if (PREPARED_DATA_DIR / "val").exists() else data_dir
    val_metrics = model.val(
        data=str(val_source),
        imgsz=imgsz,
        device=resolved_device,
        split="val",
        plots=True,
    )

    # Detailed per-image pass over original data/val/ to collect exact error cases
    val_dir = data_dir / "val"
    misclassified_dir = weights.parent.parent / "misclassified"
    confusion: Counter[tuple[str, str]] = Counter()
    misclassified: list[tuple[Path, str, str, float]] = []
    total = 0
    correct = 0

    for true_cls in EXPECTED_CLASSES:
        for img_path in iter_images(val_dir / true_cls):
            with Image.open(img_path) as raw_img:
                clean_img = ImageOps.exif_transpose(raw_img).convert("RGB")
            pred = model.predict(
                source=clean_img,
                imgsz=imgsz,
                device=resolved_device,
                verbose=False,
            )[0]
            top_idx = int(pred.probs.top1)
            pred_cls = pred.names[top_idx]
            conf = float(pred.probs.top1conf)

            total += 1
            confusion[(true_cls, pred_cls)] += 1
            if pred_cls == true_cls:
                correct += 1
            else:
                misclassified.append((img_path, true_cls, pred_cls, conf))
                save_annotated_image(
                    src_path=img_path,
                    dst_path=misclassified_dir / f"true-{true_cls}__pred-{pred_cls}__{img_path.name}",
                    title_text=f"PRED: {format_verdict(pred_cls)} ({conf * 100:.1f}%)",
                    subtitle_text=f"TRUE: {format_verdict(true_cls)} | File: {img_path.name}",
                    banner_color=(160, 40, 40),
                )

    accuracy = (correct / total) if total else 0.0
    print(f"\nValidation Top-1 Accuracy : {accuracy * 100:.2f}% ({correct}/{total})")
    print(f"Ultralytics val top1      : {val_metrics.top1 * 100:.2f}%")

    # Print confusion matrix table
    print("\nConfusion Matrix (rows = True, cols = Predicted):")
    header = f"{'True \\ Pred':<15}" + "".join(f"{c:>14}" for c in EXPECTED_CLASSES)
    print(header)
    print("-" * len(header))
    for true_cls in EXPECTED_CLASSES:
        row = f"{true_cls:<15}" + "".join(
            f"{confusion[(true_cls, pred_cls)]:>14}" for pred_cls in EXPECTED_CLASSES
        )
        print(row)

    # Print per-class precision, recall, F1
    print("\nPer-Class Metrics:")
    for cls_name in EXPECTED_CLASSES:
        tp = confusion[(cls_name, cls_name)]
        fp = sum(confusion[(other, cls_name)] for other in EXPECTED_CLASSES if other != cls_name)
        fn = sum(confusion[(cls_name, other)] for other in EXPECTED_CLASSES if other != cls_name)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        print(
            f"  - {cls_name:<12}: Precision={precision * 100:5.1f}% | "
            f"Recall={recall * 100:5.1f}% | F1={f1 * 100:5.1f}%"
        )

    if misclassified:
        print(f"\nSaved {len(misclassified)} misclassified image(s) for review in: {misclassified_dir}")
        for img_path, true_cls, pred_cls, conf in misclassified:
            print(f"  * {img_path.name}: true={true_cls}, pred={pred_cls} ({conf * 100:.1f}%)")
    else:
        print("\nZero misclassifications on the validation set!")

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "misclassified_count": len(misclassified),
        "confusion": dict(confusion),
    }


# =============================================================================
# 6. STEP 4 — BLIND TEST PREDICTION (Unsorted `data/test/` Review Output)
# =============================================================================

def predict_blind_test(
    weights: Path,
    source: Path = DATA_DIR / "test",
    output_dir: Path = RUNS_DIR / "blind_test",
    imgsz: int = 224,
    device: str = "auto",
) -> Path:
    """
    Run blind prediction on an unsorted image folder (or a single image).

    For each photo, YOLO predicts the class and saves:
      1. A labeled review image in `<output_dir>/labeled/` with the verdict banner
         ("Actual Skin Lesion!" or "Dirt / Makeup!") and confidence score.
      2. A CSV report `<output_dir>/predictions.csv` listing every filename,
         predicted class, verdict, and class probabilities.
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

    print("\n" + "=" * 72)
    print("STEP 4: BLIND TEST PREDICTION")
    print("=" * 72)
    print(f"Weights    : {weights}")
    print(f"Source     : {source} ({len(image_paths)} image(s))")
    print(f"Output dir : {output_dir}")

    labeled_dir = output_dir / "labeled"
    labeled_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "predictions.csv"

    rows: list[dict] = []
    verdict_counts: Counter[str] = Counter()

    for img_path in image_paths:
        # Normalize EXIF orientation before inference so portrait phone shots match training
        with Image.open(img_path) as raw_img:
            clean_img = ImageOps.exif_transpose(raw_img).convert("RGB")

        result = model.predict(
            source=clean_img,
            imgsz=imgsz,
            device=resolved_device,
            verbose=False,
        )[0]

        probs_tensor = result.probs.data.tolist()
        names = result.names
        class_probs = {names[i]: float(probs_tensor[i]) for i in range(len(probs_tensor))}

        top_idx = int(result.probs.top1)
        pred_cls = names[top_idx]
        conf = float(result.probs.top1conf)
        verdict = format_verdict(pred_cls)
        verdict_counts[pred_cls] += 1

        # Save an annotated review copy prefixed with the predicted class for easy visual scanning
        out_image = labeled_dir / f"{pred_cls}__{img_path.stem}.jpg"
        save_annotated_image(
            src_path=img_path,
            dst_path=out_image,
            title_text=f"{verdict}  ({conf * 100:.1f}%)",
            subtitle_text=f"File: {img_path.name}",
            banner_color=VERDICT_COLORS.get(pred_cls, (60, 60, 60)),
        )

        rows.append(
            {
                "filename": img_path.name,
                "predicted_class": pred_cls,
                "verdict": verdict,
                "confidence": round(conf, 4),
                "prob_lesion": round(class_probs.get("lesion", 0.0), 4),
                "prob_dirt_makeup": round(class_probs.get("dirt_makeup", 0.0), 4),
                "labeled_image": str(out_image.relative_to(PROJECT_ROOT)),
            }
        )

    # Export summary CSV for spreadsheet review or presentation slides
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
# 7. STEP 5 — INTERACTIVE WEB DEMO (Gradio — Ready for Local & HF Spaces)
# =============================================================================

def build_demo_interface(weights: Path, imgsz: int = 224, device: str = "auto"):
    """
    Build the Gradio interactive demo app.

    Users upload a skin spot photo and immediately receive:
      - Headline verdict: "Actual Skin Lesion!" or "Dirt / Makeup!"
      - Confidence breakdown for both classes
      - Medical disclaimer banner
    """
    import gradio as gr

    resolved_device = get_device(device)
    model = load_yolo_model(weights)

    def classify_photo(image: Image.Image | None) -> tuple[str, dict[str, float]]:
        if image is None:
            return "Upload a photo of a skin spot to get a prediction.", {}

        clean_img = ImageOps.exif_transpose(image).convert("RGB")
        result = model.predict(
            source=clean_img,
            imgsz=imgsz,
            device=resolved_device,
            verbose=False,
        )[0]

        probs_list = result.probs.data.tolist()
        names = result.names
        top_idx = int(result.probs.top1)
        pred_cls = names[top_idx]
        conf = float(result.probs.top1conf)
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
            f"**Confidence:** {conf * 100:.1f}%\n\n"
            f"{advice}"
        )

        # Return human-readable class labels with probabilities for Gradio's bar chart
        label_scores = {
            format_verdict(names[i]): float(probs_list[i])
            for i in range(len(probs_list))
        }
        return verdict_md, label_scores

    return gr.Interface(
        fn=classify_photo,
        inputs=gr.Image(type="pil", label="Upload a Skin Spot Photo"),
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
) -> None:
    """Launch the local Gradio web demo in the browser."""
    print("\n" + "=" * 72)
    print("STEP 5: LAUNCHING SPOTCHECK AI INTERACTIVE DEMO")
    print("=" * 72)
    print(f"Weights: {weights}")
    app = build_demo_interface(weights=weights, imgsz=imgsz, device=device)
    app.launch(server_port=port, share=share)


# =============================================================================
# 8. CLI ENTRYPOINT & FULL PIPELINE ORCHESTRATION
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    """Define CLI subcommands for every stage of the SpotCheck AI workflow."""
    parser = argparse.ArgumentParser(
        description="SpotCheck AI — YOLO11 Skin Lesions vs. Dirt & Makeup Pipeline",
    )
    subparsers = parser.add_subparsers(dest="command")

    # Shared default arguments helper
    def add_common_data_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data", type=Path, default=DATA_DIR, help="Path to dataset folder")
        p.add_argument("--imgsz", type=int, default=224, help="Input image size for YOLO11-cls")
        p.add_argument("--device", type=str, default="auto", help="Device: 'auto', 'cpu', or '0'")

    # Subcommand: check
    p_check = subparsers.add_parser("check", help="Step 1: Audit dataset folders and images")
    p_check.add_argument("--data", type=Path, default=DATA_DIR, help="Path to dataset folder")

    # Subcommand: train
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

    # Subcommand: eval
    p_eval = subparsers.add_parser("eval", help="Step 3: Validate model and save misclassifications")
    add_common_data_args(p_eval)
    p_eval.add_argument("--weights", type=Path, default=default_weights_path(), help="Path to best.pt")

    # Subcommand: predict
    p_pred = subparsers.add_parser("predict", help="Step 4: Run blind test prediction on data/test/")
    p_pred.add_argument("--weights", type=Path, default=default_weights_path(), help="Path to best.pt")
    p_pred.add_argument("--source", type=Path, default=DATA_DIR / "test", help="Image file or folder")
    p_pred.add_argument("--output", type=Path, default=RUNS_DIR / "blind_test", help="Output folder")
    p_pred.add_argument("--imgsz", type=int, default=224, help="Inference image size")
    p_pred.add_argument("--device", type=str, default="auto", help="Device: 'auto', 'cpu', or '0'")

    # Subcommand: demo
    p_demo = subparsers.add_parser("demo", help="Step 5: Launch interactive Gradio upload demo")
    p_demo.add_argument("--weights", type=Path, default=default_weights_path(), help="Path to best.pt")
    p_demo.add_argument("--imgsz", type=int, default=224, help="Inference image size")
    p_demo.add_argument("--device", type=str, default="auto", help="Device: 'auto', 'cpu', or '0'")
    p_demo.add_argument("--port", type=int, default=7860, help="Local web server port")
    p_demo.add_argument("--share", action="store_true", help="Create a public Gradio share link")

    # Subcommand: all (Steps 1 -> 4 in one command)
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
    p_all.add_argument("--launch-demo", action="store_true", help="Also launch the Gradio demo after predict")

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    # Running `python main.py` directly (e.g., PyCharm Play button) runs the full pipeline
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
        )

    elif command == "predict":
        predict_blind_test(
            weights=args.weights,
            source=args.source,
            output_dir=args.output,
            imgsz=args.imgsz,
            device=args.device,
        )

    elif command == "demo":
        launch_demo(
            weights=args.weights,
            imgsz=args.imgsz,
            device=args.device,
            port=args.port,
            share=args.share,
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
        )
        predict_blind_test(
            weights=best_weights,
            source=args.data / "test",
            output_dir=RUNS_DIR / "blind_test",
            imgsz=args.imgsz,
            device=args.device,
        )
        print("\n" + "=" * 72)
        print("PIPELINE FINISHED! To launch the interactive web demo, run:")
        print(f"    python main.py demo --weights {best_weights.relative_to(PROJECT_ROOT)}")
        print("=" * 72)

        if args.launch_demo:
            launch_demo(weights=best_weights, imgsz=args.imgsz, device=args.device)


if __name__ == "__main__":
    main()
