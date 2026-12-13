from ultralytics import YOLO
import matplotlib.pyplot as plt
from PIL import Image

# Load a pretrained YOLO model
model = YOLO("yolov8n.pt")
print("YOLO classes:", model.names)
road_classes = [
    "car",
    "truck",
    "bus",
    "bicycle",
    "motorcycle",
    "traffic light"
]

for class_name in road_classes:
    print(class_name, "->", class_name in model.names.values())

# Select one BDD100K image
image_path = "data/data/b1c66a42-6f7d68ca.jpg"

# Run object detection
results = model(image_path)
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        label = model.names[class_id]

        print(f"{label}: {confidence:.2f}")

# Display the predictions
annotated_image = results[0].plot()

plt.figure(figsize=(12, 7))
plt.imshow(annotated_image)
plt.axis("off")
plt.title("YOLO Object Detection")
plt.show()

print(model.names)

