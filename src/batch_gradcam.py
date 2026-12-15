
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

ENVIRONMENT_DIR = "data/environmental_tests"

CONDITIONS = [
    "original",
    "dark",
    "low_contrast",
    "blurred",
    "noisy"
]

OUTPUT_DIR = "results/environmental_gradcam"

IMAGE_SIZE = (384, 640)

for condition in CONDITIONS:
    os.makedirs(
        os.path.join(OUTPUT_DIR, condition, "overlays"),
        exist_ok=True
    )


# --------------------------------------------------
# 2. Load model and image filenames
# --------------------------------------------------

model = YOLO(MODEL_PATH)
network = model.model
network.eval()

original_dir = os.path.join(ENVIRONMENT_DIR, "original")

image_filenames = sorted([
    filename
    for filename in os.listdir(original_dir)
    if filename.lower().endswith((".jpg", ".jpeg", ".png"))
])

print("Images selected:", len(image_filenames))
print("Conditions:", CONDITIONS)

rows = []



# --------------------------------------------------
# 3. Process each image
# --------------------------------------------------

for condition in CONDITIONS:
    condition_dir = os.path.join(ENVIRONMENT_DIR, condition)

    for image_number, filename in enumerate(image_filenames):
        print(
            f"\nProcessing {condition}: "
            f"image {image_number + 1}/{len(image_filenames)}"
        )

        image_path = os.path.join(condition_dir, filename)
        image = cv2.imread(image_path)

        if image is None:
            print("Could not load:", image_path)
            continue

        # Preprocess image
        resized = LetterBox(new_shape=IMAGE_SIZE)(image=image)

        resized_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        image_tensor = torch.from_numpy(
            np.ascontiguousarray(resized_rgb.transpose(2, 0, 1))
        ).float().unsqueeze(0) / 255.0

        image_tensor.requires_grad_(True)

        activations = []
        hook = None

        def capture_activations(module, inputs, output):
            activations.append(output)
            output.retain_grad()

        try:

            # --------------------------------------------------
            # 4. First forward pass: select prediction
            # --------------------------------------------------

            with torch.enable_grad():

                with torch.no_grad():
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

                print("Selected prediction location:", location_index)

                # Select feature layer based on detection scale
                if location_index < 3840:
                    target_layer = 15
                    print("Detection scale: P3 (layer 15)")

                elif location_index < 4800:
                    target_layer = 18
                    print("Detection scale: P4 (layer 18)")

                else:
                    target_layer = 21
                    print("Detection scale: P5 (layer 21)")

                # --------------------------------------------------
                # 5. Second forward pass: capture activations
                # --------------------------------------------------

                hook = network.model[target_layer].register_forward_hook(
                    capture_activations
                )

                output = network(image_tensor)

                predictions = output[0]
                class_scores = predictions[:, 4:, :]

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

                print("Original image dimensions:", image.shape)
                print("Model input dimensions:", image_tensor.shape)
                print("Raw model bounding box:", box.tolist())
                print("Mapped bounding box:", x1, y1, x2, y2)

                # Backpropagation
                network.zero_grad()

                target_score.backward()

                gradients = activations[0].grad

                if gradients is None:
                    raise RuntimeError("Gradients were not captured.")

            # --------------------------------------------------
            # 6. Generate Grad-CAM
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
            # 7. Measure activation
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

            total_activation = float(heatmap.sum())
            inside_activation_sum = float(inside.sum())

            inside_activation_percentage = (
                100 * inside_activation_sum / total_activation
                if total_activation > 0 else 0
            )

            print(
                "Inside activation percentage:",
                inside_activation_percentage
            )

            ratio = (
                outside_mean / inside_mean
                if inside_mean > 0 else None
            )

            # --------------------------------------------------
            # 8. Save overlay
            # --------------------------------------------------

            heatmap_color = cv2.applyColorMap(
                np.uint8(255 * heatmap),
                cv2.COLORMAP_JET
            )

            mask = heatmap > 0.05

            print("Pixels above 0.25:", np.sum(heatmap > 0.25))
            print("Pixels above 0.10:", np.sum(heatmap > 0.10))
            print("Pixels above 0.01:", np.sum(heatmap > 0.01))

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

            overlay_dir = os.path.join(OUTPUT_DIR, condition, "overlays")

            cv2.imwrite(
                os.path.join(
                    overlay_dir,
                    f"gradcam_{filename}"
            ),
                overlay
            )

            # --------------------------------------------------
            # 9. Record results
            # --------------------------------------------------

            class_name = model.names[class_index]

            rows.append({
                "condition": condition,
                "image": filename,
                "class": class_name,
                "confidence": float(target_score.item()),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "inside_activation": inside_mean,
                "outside_activation": outside_mean,
                "outside_inside_ratio": ratio,
                "inside_activation_percentage": inside_activation_percentage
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
            if hook is not None:
                hook.remove()


# --------------------------------------------------
# 10. Export CSV
# --------------------------------------------------

csv_path = os.path.join(
    OUTPUT_DIR,
    "environmental_gradcam_metrics.csv"
)

if rows:

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nEnvironmental Grad-CAM complete!")
    print("Total results:", len(rows))
    print("CSV saved:", csv_path)
    print("Overlays saved in:", OUTPUT_DIR)

else:
    print("No images were successfully processed.")
