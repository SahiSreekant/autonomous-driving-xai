
import json
import os
import random
import matplotlib.pyplot as plt
from ultralytics import YOLO

# Load dataset
with open("data/annotations/samples.json", "r") as file:
    data = json.load(file)

# Load model
model = YOLO("yolov8n.pt")

# Use the same random seed and sample selection
random.seed(42)
selected_samples = random.sample(data["samples"], 20)

# Display images
for i, sample in enumerate(selected_samples):

    filename = os.path.basename(sample["filepath"])
    image_path = os.path.join("data", "data", filename)

    if not os.path.exists(image_path):
        continue

    results = model(image_path, verbose=False)

    annotated_image = results[0].plot()

    plt.figure(figsize=(12, 7))
    plt.imshow(annotated_image)
    plt.title(f"Image {i+1}/20: {filename}")
    plt.axis("off")
    plt.show()
    