import json
import os

with open("data/annotations/samples.json", "r", encoding="utf-8") as file:
    data = json.load(file)

target = "b1c66a42-6f7d68ca.jpg"

for sample in data["samples"]:
    if os.path.basename(sample["filepath"]) == target:
        detections = sample["detections"]["detections"]

        print("Ground-truth objects:", len(detections))
        print("\nObject labels:")

        for detection in detections:
            print(detection["label"])

        break