
import os
import json
import csv
import torch
import cv2
import numpy as np

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MODEL_PATH = "yolov8n.pt"
ANNOTATION_PATH = "data/annotations/samples.json"

OUTPUT_DIR = "results/batch_gradcam"
OVERLAY_DIR = os.path.join(OUTPUT_DIR, "overlays")

IMAGE_SIZE = (384, 640)
NUM_IMAGES = 20

os.makedirs(OVERLAY_DIR, exist_ok=True)


# --------------------------------------------------
# 2. Load model and dataset
# --------------------------------------------------

model = YOLO(MODEL_PATH)
network = model.model
network.eval()

with open(ANNOTATION_PATH, "r") as file:
    data = json.load(file)

samples = data["samples"][:NUM_IMAGES]

rows = []


# --------------------------------------------------
# 3. Process each image
# --------------------------------------------------

for image_number, sample in enumerate(samples):

    print(f"\nProcessing image {image_number + 1}/{len(samples)}")

    image_path = os.path.join(
        "data/data",
        os.path.basename(sample["filepath"])
    )

    image = cv2.imread(image_path)

    if image is None:
        print("Could not load:", image_path)
        continue

    # Preprocess image
    resized = LetterBox(new_shape=IMAGE_SIZE)(image=image)

    image_tensor = torch.from_numpy(
        np.ascontiguousarray(resized.transpose(2, 0, 1))
    ).float().unsqueeze(0) / 255.0

    image_tensor.requires_grad_(True)

    activations = []

    def capture_activations(module, inputs, output):
        activations.append(output)
        output.retain_grad()

    hook = network.model[18].register_forward_hook(
        capture_activations
    )

    try:

        # --------------------------------------------------
        # 4. Forward pass and prediction selection
        # --------------------------------------------------

        with torch.enable_grad():

            output = network(image_tensor)

            predictions = output[0]
            class_scores = predictions[:, 4:, :]

            best_class_index = class_scores.argmax(dim=1)

            best_location = (
                class_scores.max(dim=1).values.argmax(dim=1)
            )

            class_index = best_class_index[
                0, best_location[0]
            ].item()

            location_index = best_location[0].item()

            target_score = class_scores[
                0, class_index, location_index
            ]

            # Get target bounding box
            box = predictions[0, :4, location_index]

            cx, cy, width, height = box.tolist()

            x1 = (cx - width / 2) * 2
            y1 = (cy - height / 2 - 12) * 2
            x2 = (cx + width / 2) * 2
            y2 = (cy + height / 2 - 12) * 2

            # Backpropagation
            network.zero_grad()
            target_score.backward()

            gradients = activations[0].grad

        # --------------------------------------------------
        # 5. Generate Grad-CAM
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

        print("Heatmap min:", heatmap.min())
        print("Heatmap max:", heatmap.max())
        print("Heatmap mean:", heatmap.mean())

        # Resize and remove letterbox padding
        heatmap = cv2.resize(heatmap, IMAGE_SIZE[::-1])
        heatmap = heatmap[12:372, :]

        heatmap = cv2.resize(
            heatmap,
            (image.shape[1], image.shape[0])
        )

        # --------------------------------------------------
        # 6. Measure activation
        # --------------------------------------------------

        x1i = max(0, int(x1))
        y1i = max(0, int(y1))
        x2i = min(image.shape[1], int(x2))
        y2i = min(image.shape[0], int(y2))

        if x2i <= x1i or y2i <= y1i:
            print("Invalid bounding box. Skipping.")
            continue

        inside = heatmap[y1i:y2i, x1i:x2i]

        outside_mask = np.ones(heatmap.shape, dtype=bool)
        outside_mask[y1i:y2i, x1i:x2i] = False

        inside_mean = float(inside.mean())
        outside_mean = float(heatmap[outside_mask].mean())

        ratio = (
            outside_mean / inside_mean
            if inside_mean > 0 else None
        )

        # --------------------------------------------------
        # 7. Save overlay
        # --------------------------------------------------

        heatmap_color = cv2.applyColorMap(
            np.uint8(255 * heatmap),
            cv2.COLORMAP_JET
        )

        mask = heatmap > 0.05
        

        print("Pixels above 0.25:", np.sum(heatmap > 0.25))
        print("Pixels above 0.10:", np.sum(heatmap > 0.10))
        print("Pixels above 0.01:", np.sum(heatmap > 0.01))

        # Blend using NumPy
        blended = (
            0.6 * image.astype(np.float32)
            + 0.4 * heatmap_color.astype(np.float32)
        )

        blended = np.clip(
            blended, 0, 255
        ).astype(np.uint8)

        overlay = image.copy()
        overlay[mask] = blended[mask]

        # Draw target bounding box
        cv2.rectangle(
            overlay,
            (x1i, y1i),
            (x2i, y2i),
            (0, 0, 255),
            3
        )

        filename = os.path.basename(image_path)

        cv2.imwrite(
            os.path.join(
                OVERLAY_DIR,
                f"gradcam_{filename}"
            ),
            overlay
        )

        # --------------------------------------------------
        # 8. Record results
        # --------------------------------------------------

        class_name = model.names[class_index]

        rows.append({
            "image": filename,
            "class": class_name,
            "confidence": float(target_score.item()),
            "inside_activation": inside_mean,
            "outside_activation": outside_mean,
            "outside_inside_ratio": ratio
        })

        print("Class:", class_name)
        print("Confidence:", round(float(target_score.item()), 4))
        print("Inside activation:", inside_mean)
        print("Outside activation:", outside_mean)
        print("Outside/inside ratio:", ratio)

    except Exception as error:
        import traceback

        print("Error processing image:", error)
        traceback.print_exc()

    finally:
        hook.remove()


# --------------------------------------------------
# 9. Export CSV
# --------------------------------------------------

csv_path = os.path.join(
    OUTPUT_DIR,
    "batch_gradcam_metrics.csv"
)

if rows:

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nBatch Grad-CAM complete!")
    print("Images processed:", len(rows))
    print("CSV saved:", csv_path)
    print("Overlays saved:", OVERLAY_DIR)

else:
    print("No images were successfully processed.")
