
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
import cv2
import numpy as np


# --------------------------------------------------
# 1. Load model and image
# --------------------------------------------------

model = YOLO("yolov8n.pt")
network = model.model

image_path = "data/data/b1c66a42-6f7d68ca.jpg"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(image_path)

resized = LetterBox(new_shape=(384, 640))(image=image)

image_tensor = torch.from_numpy(
    np.ascontiguousarray(resized.transpose(2, 0, 1))
).float().unsqueeze(0) / 255.0

image_tensor.requires_grad_(True)


# --------------------------------------------------
# 2. Capture activations from layer 18
# --------------------------------------------------

activations = []

def capture_activations(module, inputs, output):
    activations.append(output)
    output.retain_grad()

hook = network.model[18].register_forward_hook(
    capture_activations
)

network.eval()


# --------------------------------------------------
# 3. Run model and select strongest prediction
# --------------------------------------------------

with torch.enable_grad():

    output = network(image_tensor)

    predictions = output[0]
    class_scores = predictions[:, 4:, :]

    best_score = class_scores.max()

    best_class_index = class_scores.argmax(dim=1)
    best_location = class_scores.max(dim=1).values.argmax(dim=1)

    class_index = best_class_index[
        0, best_location[0]
    ].item()

    location_index = best_location[0].item()

    target_score = class_scores[
        0, class_index, location_index
    ]

    print("Predicted class:", class_index)
    print("Prediction location:", location_index)
    print("Target score:", target_score.item())

    # Calculate target bounding box
    target_box = predictions[0, :4, location_index]

    cx, cy, width, height = target_box.tolist()

    # Convert from model-input coordinates to original image
    target_x1 = (cx - width / 2) * 2
    target_y1 = (cy - height / 2 - 12) * 2
    target_x2 = (cx + width / 2) * 2
    target_y2 = (cy + height / 2 - 12) * 2

    print(
        "Grad-CAM target box:",
        target_x1,
        target_y1,
        target_x2,
        target_y2
    )

    # Calculate gradients
    network.zero_grad()
    target_score.backward()

    gradients = activations[0].grad

    print("Gradient shape:", gradients.shape)
    print("Gradient minimum:", gradients.min().item())
    print("Gradient maximum:", gradients.max().item())


# --------------------------------------------------
# 4. Generate Grad-CAM heatmap
# --------------------------------------------------

weights = gradients.mean(
    dim=(2, 3),
    keepdim=True
)

cam = (weights * activations[0]).sum(dim=1)

cam = torch.relu(cam)

cam = cam - cam.min()
cam = cam / (cam.max() + 1e-8)

heatmap = cam.squeeze().detach().cpu().numpy()


# --------------------------------------------------
# 5. Resize heatmap and correct letterbox padding
# --------------------------------------------------

heatmap = cv2.resize(heatmap, (640, 384))

# Remove 12 pixels of padding from top and bottom
heatmap = heatmap[12:372, :]

# Resize to original image dimensions
heatmap = cv2.resize(
    heatmap,
    (image.shape[1], image.shape[0])
)


# --------------------------------------------------
# 6. Measure activation inside and outside target box
# --------------------------------------------------

x1i = max(0, int(target_x1))
y1i = max(0, int(target_y1))
x2i = min(image.shape[1], int(target_x2))
y2i = min(image.shape[0], int(target_y2))

inside = heatmap[y1i:y2i, x1i:x2i]

outside_mask = np.ones(heatmap.shape, dtype=bool)
outside_mask[y1i:y2i, x1i:x2i] = False

inside_mean = inside.mean()
outside_mean = heatmap[outside_mask].mean()
overall_mean = heatmap.mean()

print("\n--- Grad-CAM Activation Measurements ---")
print("Mean activation inside target:", inside_mean)
print("Mean activation outside target:", outside_mean)
print("Overall mean activation:", overall_mean)


# --------------------------------------------------
# 7. Save raw heatmap
# --------------------------------------------------

cv2.imwrite(
    "results/gradcam_heatmap.png",
    (heatmap * 255).astype(np.uint8)
)

print("\nGrad-CAM heatmap saved!")


# --------------------------------------------------
# 8. Create overlay
# --------------------------------------------------

heatmap_color = cv2.applyColorMap(
    np.uint8(255 * heatmap),
    cv2.COLORMAP_JET
)

mask = heatmap > 0.25

overlay = image.copy()

overlay[mask] = cv2.addWeighted(
    image[mask],
    0.6,
    heatmap_color[mask],
    0.4,
    0
)


# --------------------------------------------------
# 9. Draw YOLO truck detections
# --------------------------------------------------

# Remove hook before separate inference
hook.remove()

results = model.predict(
    source=image,
    imgsz=(384, 640),
    verbose=False
)

for detection in results[0].boxes:

    class_id = int(detection.cls[0])

    if model.names[class_id] == "truck":

        gx1, gy1, gx2, gy2 = map(
            int,
            detection.xyxy[0]
        )

        cv2.rectangle(
            overlay,
            (gx1, gy1),
            (gx2, gy2),
            (0, 255, 0),
            3
        )

        cv2.putText(
            overlay,
            "truck",
            (gx1, max(gy1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


# --------------------------------------------------
# 10. Draw exact Grad-CAM target box
# --------------------------------------------------

cv2.rectangle(
    overlay,
    (x1i, y1i),
    (x2i, y2i),
    (0, 0, 255),
    3
)

cv2.putText(
    overlay,
    "Grad-CAM target",
    (x1i, max(y1i - 10, 20)),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 0, 255),
    2
)


# --------------------------------------------------
# 11. Save final overlay
# --------------------------------------------------

cv2.imwrite(
    "results/gradcam_overlay.png",
    overlay
)

print("Improved Grad-CAM overlay saved!")

print("\n--- Final Heatmap Information ---")
print("Heatmap shape:", heatmap.shape)
print("Heatmap minimum:", heatmap.min())
print("Heatmap maximum:", heatmap.max())
print("Gradient tracking:", target_score.requires_grad)
