
import csv
import json
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_PATH = ROOT / "data" / "annotations" / "samples.json"
GRADCAM_CSV_PATH = (
    ROOT / "results" / "batch_gradcam" / "batch_gradcam_metrics.csv"
)
OUTPUT_PATH = (
    ROOT / "results" / "batch_gradcam" / "gradcam_correctness.csv"
)

IOU_THRESHOLD = 0.5


def calculate_iou(box1, box2):
    """Calculate IoU between two boxes in xyxy format."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)
    intersection = intersection_width * intersection_height

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union == 0:
        return 0.0

    return intersection / union



def convert_ground_truth_box(detection, image_width, image_height):
    """Convert normalized top-left-width-height box to pixel xyxy."""
    x, y, width, height = detection["bounding_box"]

    x1 = x * image_width
    y1 = y * image_height
    x2 = (x + width) * image_width
    y2 = (y + height) * image_height

    x1 = max(0, min(x1, image_width))
    y1 = max(0, min(y1, image_height))
    x2 = max(0, min(x2, image_width))
    y2 = max(0, min(y2, image_height))

    return [x1, y1, x2, y2]



def main():
    with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    # Match samples by image filename
    samples_by_filename = {}

    for sample in dataset["samples"]:
        filename = Path(sample["filepath"]).name
        samples_by_filename[filename] = sample

    results = []

    with open(GRADCAM_CSV_PATH, "r", newline="", encoding="utf-8") as file:
        gradcam_rows = list(csv.DictReader(file))

    for row in gradcam_rows:
        filename = Path(row["image"]).name
        predicted_class = row["class"]

        predicted_box = [
            float(row["x1"]),
            float(row["y1"]),
            float(row["x2"]),
            float(row["y2"]),
        ]

        if filename not in samples_by_filename:
            print(f"Warning: No annotation found for {filename}")
            continue

        sample = samples_by_filename[filename]
        image_width = sample["metadata"]["width"]
        image_height = sample["metadata"]["height"]

        ground_truth = sample["detections"]["detections"]

        best_iou = 0.0
        best_gt_class = ""
        best_gt_index = ""

        for index, detection in enumerate(ground_truth):
            gt_class = detection["label"]

            gt_box = convert_ground_truth_box(
                detection, image_width, image_height
            )

            iou = calculate_iou(predicted_box, gt_box)

            if iou > best_iou:
                best_iou = iou
                best_gt_class = gt_class
                best_gt_index = index

        class_matches = predicted_class == best_gt_class
        is_correct = class_matches and best_iou >= IOU_THRESHOLD

        status = "TP" if is_correct else "FP"

        results.append({
            "image": filename,
            "predicted_class": predicted_class,
            "class_score": row["confidence"],
            "best_ground_truth_class": best_gt_class,
            "best_iou": round(best_iou, 4),
            "class_matches": class_matches,
            "status": status,
            "inside_activation_percentage": row[
                "inside_activation_percentage"
            ],
            "outside_inside_ratio": row["outside_inside_ratio"],
        })

        print(
            f"{filename}: {status} | "
            f"Predicted: {predicted_class} | "
            f"Best IoU: {best_iou:.4f}"
        )

    if not results:
        print("No results were generated. Check the annotation filenames.")
        return

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    true_positives = sum(r["status"] == "TP" for r in results)
    false_positives = sum(r["status"] == "FP" for r in results)

    print("\nDetection correctness summary")
    print("-----------------------------")
    print(f"Images evaluated: {len(results)}")
    print(f"Correct detections (TP): {true_positives}")
    print(f"Incorrect detections (FP): {false_positives}")
    print(f"Output saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
