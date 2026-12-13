
import os
import json
import csv
import cv2
import numpy as np

# --------------------------------------------------
# 1. Paths and settings
# --------------------------------------------------

ANNOTATION_PATH = "data/annotations/samples.json"
CSV_PATH = "results/batch_gradcam/batch_gradcam_metrics.csv"
OVERLAY_DIR = "results/batch_gradcam/overlays"

OUTPUT_PATH = "results/batch_gradcam/comparison_sheet.jpg"

THUMB_WIDTH = 320
THUMB_HEIGHT = 180
LABEL_HEIGHT = 35

# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

with open(ANNOTATION_PATH, "r") as f:
    data = json.load(f)

with open(CSV_PATH, "r") as f:
    reader = csv.DictReader(f)
    metrics = {
        row["image"]: row
        for row in reader
    }

samples = data["samples"][:20]

# Two samples per row, each with original + overlay
canvas_width = THUMB_WIDTH * 4
canvas_height = (THUMB_HEIGHT + LABEL_HEIGHT) * 10

sheet = np.full(
    (canvas_height, canvas_width, 3),
    245,
    dtype=np.uint8
)

# --------------------------------------------------
# 3. Resize images while preserving aspect ratio
# --------------------------------------------------

def fit_image(image):

    h, w = image.shape[:2]

    scale = min(
        THUMB_WIDTH / w,
        THUMB_HEIGHT / h
    )

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h))

    canvas = np.zeros(
        (THUMB_HEIGHT, THUMB_WIDTH, 3),
        dtype=np.uint8
    )

    x = (THUMB_WIDTH - new_w) // 2
    y = (THUMB_HEIGHT - new_h) // 2

    canvas[y:y + new_h, x:x + new_w] = resized

    return canvas

# --------------------------------------------------
# 4. Build comparison sheet
# --------------------------------------------------

processed = 0

for i, sample in enumerate(samples):

    filename = os.path.basename(sample["filepath"])

    original_path = os.path.join(
        "data/data",
        filename
    )

    overlay_path = os.path.join(
        OVERLAY_DIR,
        f"gradcam_{filename}"
    )

    original = cv2.imread(original_path)
    overlay = cv2.imread(overlay_path)

    if original is None or overlay is None:
        print("Missing image:", filename)
        continue

    original = fit_image(original)
    overlay = fit_image(overlay)

    metric = metrics.get(filename, {})

    class_name = metric.get("class", "Unknown")

    confidence = metric.get("confidence", "N/A")

    try:
        confidence = f"{float(confidence):.3f}"
    except (ValueError, TypeError):
        confidence = "N/A"

    # Two samples per row
    row = i // 2
    pair = i % 2

    x_original = pair * 2 * THUMB_WIDTH
    x_overlay = x_original + THUMB_WIDTH

    y = row * (THUMB_HEIGHT + LABEL_HEIGHT)

    # Add labels
    label_original = f"{i+1}. ORIGINAL: {filename}"
    label_overlay = f"{i+1}. GRAD-CAM: {class_name} ({confidence})"

    cv2.putText(
        sheet,
        label_original[:43],
        (x_original + 5, y + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (0, 0, 0),
        1
    )

    cv2.putText(
        sheet,
        label_overlay[:43],
        (x_overlay + 5, y + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (0, 0, 0),
        1
    )

    # Place images
    image_y = y + LABEL_HEIGHT

    sheet[
        image_y:image_y + THUMB_HEIGHT,
        x_original:x_original + THUMB_WIDTH
    ] = original

    sheet[
        image_y:image_y + THUMB_HEIGHT,
        x_overlay:x_overlay + THUMB_WIDTH
    ] = overlay

    processed += 1

# --------------------------------------------------
# 5. Save comparison sheet
# --------------------------------------------------

cv2.imwrite(OUTPUT_PATH, sheet)

print("\nComparison sheet created!")
print("Images included:", processed)
print("Saved to:", OUTPUT_PATH)