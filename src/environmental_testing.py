import json
import random
import cv2
import numpy as np
import os
from pathlib import Path

def adjust_brightness(image, factor=0.6):
    """
    Reduce image brightness.
    factor < 1 makes the image darker.
    """
    return np.clip(image * factor, 0, 255).astype(np.uint8)


def adjust_contrast(image, factor=0.6):
    """
    Reduce image contrast.
    factor < 1 reduces contrast.
    """
    return cv2.convertScaleAbs(image, alpha=factor, beta=0)
def apply_motion_blur(image):
    """
    Apply horizontal motion blur.
    """
    kernel = np.zeros((5, 5))
    kernel[2, :] = 1
    kernel /= kernel.sum()

    return cv2.filter2D(image, -1, kernel)


def add_noise(image):
    """
    Add Gaussian noise to simulate degraded image quality.
    """
    noise = np.random.normal(0, 15, image.shape)

    noisy_image = image.astype(np.float32) + noise

    return np.clip(noisy_image, 0, 255).astype(np.uint8)

def test_transformations(image_path):
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Could not load image.")
        return

    # Generate transformed images
    dark = adjust_brightness(image)
    low_contrast = adjust_contrast(image)
    blurred = apply_motion_blur(image)
    noisy = add_noise(image)

    # Save results
    output_dir = Path("data/environmental_tests")
    output_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_dir / "original.jpg"), image)
    cv2.imwrite(str(output_dir / "dark.jpg"), dark)
    cv2.imwrite(str(output_dir / "low_contrast.jpg"), low_contrast)
    cv2.imwrite(str(output_dir / "blurred.jpg"), blurred)
    cv2.imwrite(str(output_dir / "noisy.jpg"), noisy)

    print("Saved all five images successfully!")

def generate_batch_transformations():

    # Load dataset annotations
    with open("data/annotations/samples.json", "r", encoding="utf-8") as file:
        data = json.load(file)

    NUM_IMAGES = 20

    # Select the exact same reproducible sample
    random.seed(42)
    selected_samples = random.sample(data["samples"], NUM_IMAGES)

    # Set seed for reproducible noise
    np.random.seed(42)

    conditions = {
        "original": None,
        "dark": adjust_brightness,
        "low_contrast": adjust_contrast,
        "blurred": apply_motion_blur,
        "noisy": add_noise
    }

    total_processed = 0

    for i, sample in enumerate(selected_samples):

        filename = os.path.basename(sample["filepath"])
        image_path = os.path.join("data", "data", filename)

        if not os.path.exists(image_path):
            print(f"Missing image: {filename}")
            continue

        image = cv2.imread(image_path)

        if image is None:
            print(f"Could not load: {filename}")
            continue

        # Generate each environmental condition
        for condition, transform in conditions.items():

            if transform is None:
                transformed = image.copy()
            else:
                transformed = transform(image)

            output_dir = Path("data/environmental_tests") / condition
            output_dir.mkdir(parents=True, exist_ok=True)

            output_path = output_dir / filename

            cv2.imwrite(str(output_path), transformed)

        total_processed += 1

        print(f"Processed {i + 1}/20: {filename}")

    print("\nBatch transformation complete!")
    print("Images processed:", total_processed)
    print("Conditions generated:", len(conditions))
    print("Total expected images:", total_processed * len(conditions))


if __name__ == "__main__":
    generate_batch_transformations()