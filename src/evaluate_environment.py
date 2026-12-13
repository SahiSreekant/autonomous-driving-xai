import json
import os
import csv
import random
from ultralytics import YOLO

# Load annotations
with open("data/annotations/samples.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# Load YOLO model
model = YOLO("yolov8n.pt")

# Evaluation settings
IOU_THRESHOLD = 0.1
NUM_IMAGES = 20

road_classes = [
    "car",
    "truck",
    "bus",
    "bicycle",
    "motorcycle",
    "traffic light"
]

conditions = [
    "original",
    "dark",
    "low_contrast",
    "blurred",
    "noisy"
]

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0
def match_predictions(predictions, ground_truth, image_width, image_height):

    matches = []
    used_ground_truth = set()

    sorted_predictions = sorted(
        predictions,
        key=lambda box: float(box.conf[0]),
        reverse=True
    )

    for prediction in sorted_predictions:

        pred_class = model.names[int(prediction.cls[0])]

        if pred_class not in road_classes:
            continue

        pred_box = prediction.xyxy[0].tolist()

        best_iou = 0
        best_index = None

        for index, detection in enumerate(ground_truth):

            if index in used_ground_truth:
                continue

            if detection["label"] != pred_class:
                continue

            x_center, y_center, width, height = detection["bounding_box"]

            gt_box = [
                (x_center - width / 2) * image_width,
                (y_center - height / 2) * image_height,
                (x_center + width / 2) * image_width,
                (y_center + height / 2) * image_height
            ]

            gt_box[0] = max(0, gt_box[0])
            gt_box[1] = max(0, gt_box[1])
            gt_box[2] = min(image_width, gt_box[2])
            gt_box[3] = min(image_height, gt_box[3])

            iou = calculate_iou(pred_box, gt_box)

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_index is not None and best_iou >= IOU_THRESHOLD:
            used_ground_truth.add(best_index)
            matches.append(pred_class)

    return matches

def calculate_metrics(matches, predictions, ground_truth):

    metrics = {}

    for class_name in road_classes:

        tp = matches.count(class_name)

        total_predictions = sum(
            1 for prediction in predictions
            if model.names[int(prediction.cls[0])] == class_name
        )

        total_ground_truth = sum(
            1 for detection in ground_truth
            if detection["label"] == class_name
        )

        fp = total_predictions - tp
        fn = total_ground_truth - tp

        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0
        )

        metrics[class_name] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": precision,
            "Recall": recall,
            "F1": f1
        }

    return metrics


# Reproduce the exact same 20-image sample
random.seed(42)
selected_samples = random.sample(data["samples"], NUM_IMAGES)

all_results = []

for condition in conditions:

    print(f"\nEvaluating condition: {condition}")

    for i, sample in enumerate(selected_samples):

        filename = os.path.basename(sample["filepath"])

        image_path = os.path.join(
            "data",
            "environmental_tests",
            condition,
            filename
        )

        if not os.path.exists(image_path):
            print(f"Missing image: {filename}")
            continue

        ground_truth = sample["detections"]["detections"]

        image_width = sample["metadata"]["width"]
        image_height = sample["metadata"]["height"]

        # Run YOLO
        results = model(image_path, verbose=False)
        predictions = results[0].boxes

        # Match predictions
        matches = match_predictions(
            predictions,
            ground_truth,
            image_width,
            image_height
        )

        # Calculate metrics
        metrics = calculate_metrics(
            matches,
            predictions,
            ground_truth
        )

        all_results.append({
            "condition": condition,
            "image": filename,
            "metrics": metrics
        })

        print(
            f"{condition}: "
            f"Image {i + 1}/{NUM_IMAGES} processed"
        )

os.makedirs("results/environmental", exist_ok=True)

output_path = "results/environmental/environmental_metrics_iou01.csv"

with open(output_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Condition",
        "Image",
        "Class",
        "TP",
        "FP",
        "FN",
        "Precision",
        "Recall",
        "F1"
    ])

    for result in all_results:

        for class_name, metrics in result["metrics"].items():

            writer.writerow([
                result["condition"],
                result["image"],
                class_name,
                metrics["TP"],
                metrics["FP"],
                metrics["FN"],
                metrics["Precision"],
                metrics["Recall"],
                metrics["F1"]
            ])

print(f"\nResults saved to {output_path}")

print("\nEnvironmental evaluation complete!")
print("Total evaluations:", len(all_results))