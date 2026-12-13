import json
import os
from ultralytics import YOLO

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

def match_predictions(predictions, ground_truth, model, image_width, image_height, threshold=0.1):

    matches = []
    used_ground_truth = set()

    for prediction in predictions:
        pred_class = model.names[int(prediction.cls[0])]
        pred_box = prediction.xyxy[0].tolist()

        best_iou = 0
        best_index = None

        for index, detection in enumerate(ground_truth):

            if index in used_ground_truth:
                continue

            if pred_class != detection["label"]:
                continue

            x_center, y_center, width, height = detection["bounding_box"]

            gt_box = [
                (x_center - width / 2) * image_width,
                (y_center - height / 2) * image_height,
                (x_center + width / 2) * image_width,
                (y_center + height / 2) * image_height
            ]

            iou = calculate_iou(pred_box, gt_box)

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_index is not None and best_iou >= threshold:
            used_ground_truth.add(best_index)
            matches.append((pred_class, best_iou))

    return matches

with open("data/annotations/samples.json", "r", encoding="utf-8") as file:
    data = json.load(file)

target = "b1c66a42-6f7d68ca.jpg"

for sample in data["samples"]:
    if os.path.basename(sample["filepath"]) == target:
        ground_truth = sample["detections"]["detections"]
        break

print("Ground-truth objects:", len(ground_truth))

model = YOLO("yolov8n.pt")

image_path = os.path.join(
    "data", "data", target
)

results = model(image_path)
results[0].show()

predictions = results[0].boxes

print("YOLO predictions:", len(predictions))

for box in predictions:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])
    label = model.names[class_id]

    x1, y1, x2, y2 = box.xyxy[0].tolist()

    print(
        f"{label} | Confidence: {confidence:.2f} | "
        f"Box: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
    )

image_width = 1280
image_height = 720

for detection in ground_truth:
    label = detection["label"]

    x_center, y_center, width, height = detection["bounding_box"]

    x1 = (x_center - width / 2) * image_width
    y1 = (y_center - height / 2) * image_height
    x2 = (x_center + width / 2) * image_width
    y2 = (y_center + height / 2) * image_height

    print(
        f"{label} | "
        f"Box: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
    )
matches = match_predictions(
    predictions,
    ground_truth,
    model,
    image_width,
    image_height
)

true_positives = len(matches)
false_positives = len(predictions) - true_positives
false_negatives = len(ground_truth) - true_positives

precision = (
    true_positives / (true_positives + false_positives)
    if true_positives + false_positives > 0 else 0
)

recall = (
    true_positives / (true_positives + false_negatives)
    if true_positives + false_negatives > 0 else 0
)

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall > 0 else 0
)

print("\nEvaluation Results")
print("------------------")
print("True Positives:", true_positives)
print("False Positives:", false_positives)
print("False Negatives:", false_negatives)
print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
print(f"F1 Score: {f1:.3f}")

for prediction in predictions:
    pred_class = model.names[int(prediction.cls[0])]
    pred_box = prediction.xyxy[0].tolist()

    best_iou = 0
    best_match = None

    for detection in ground_truth:
        gt_class = detection["label"]

        if pred_class != gt_class:
            continue

        x_center, y_center, width, height = detection["bounding_box"]

        gt_box = [
            (x_center - width / 2) * image_width,
            (y_center - height / 2) * image_height,
            (x_center + width / 2) * image_width,
            (y_center + height / 2) * image_height
        ]

        iou = calculate_iou(pred_box, gt_box)

        if iou > best_iou:
            best_iou = iou
            best_match = gt_class

    print(f"{pred_class} | Best IoU: {best_iou:.3f}")
