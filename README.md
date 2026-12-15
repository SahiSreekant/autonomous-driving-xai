# autonomous-driving-xai
An exploration of autonomous driving perception, environmental robustness, and explainable AI using YOLOv8.

## Overview

This project investigates the reliability and interpretability of object detection models in autonomous driving environments. Using YOLOv8n and driving-scene images, I evaluated how well the model detects common road objects, how its performance changes under different environmental conditions, and what its predictions reveal through explainable AI techniques.

The project focuses on three main questions:

- **Object Detection:** How accurately can YOLOv8n identify objects such as cars, trucks, buses, bicycles, motorcycles, and traffic lights?
- **Environmental Robustness:** How does detection performance change under conditions such as darkness, low contrast, blur, and image noise?
- **Explainable AI:** What can Grad-CAM visualizations reveal about the image regions associated with the model's predictions?

By combining quantitative performance evaluation with visual analysis, this project explores both the capabilities and limitations of object detection in autonomous driving applications.

## Dataset and Model

### Dataset
This project uses images from the Berkeley DeepDrive (BDD100K) dataset, which contains diverse driving scenes captured under different environmental and lighting conditions.

- Image resolution: 1280 × 720
- Dataset samples: 10,000
- Object categories evaluated: car, truck, bus, bicycle, motorcycle, and traffic light

### Model
The project uses **YOLOv8n**, a lightweight object detection model from Ultralytics.

YOLOv8n was selected to establish a baseline for evaluating object detection performance and examining how predictions change under environmental transformations.

## Experimental Methodology

The project was organized into five phases:

### Phase 1: Dataset and Model Setup
- Prepared the driving-scene image dataset.
- Configured YOLOv8n for object detection.
- Established the experimental environment and selected object categories.

### Phase 2: Baseline Object Detection
- Evaluated YOLOv8n on original driving-scene images.
- Measured precision, recall, and F1-score.
- Compared detection performance at IoU thresholds of 0.1 and 0.5.

### Phase 3: Environmental Robustness Testing
- Applied environmental transformations, including darkness, low contrast, blur, and noise.
- Evaluated detection performance under each condition.
- Compared results against original images.

### Phase 4: Explainable AI Analysis
- Implemented Grad-CAM visualizations to examine image regions associated with model predictions.
- Generated heatmaps and overlays for individual and batch predictions.
- Compared activation patterns across object categories and environmental conditions.

### Phase 5: Results Consolidation and Visualization
- Consolidated detection and Grad-CAM metrics into structured datasets.
- Generated visualizations to compare model performance and activation patterns.
- Analyzed trends, limitations, and implications for autonomous driving perception.

## Results and Key Findings

### 1. Baseline Detection Performance

At an IoU threshold of 0.1, YOLOv8n achieved varying detection performance across object categories:

| Object Class | F1-Score |
|---|---:|
| Bus | 0.667 |
| Car | 0.498 |
| Traffic Light | 0.246 |
| Truck | 0.235 |
| Bicycle | 0.000 |
| Motorcycle | 0.000 |

Performance decreased substantially at an IoU threshold of 0.5, indicating difficulty achieving more precise bounding-box localization.

### 2. Environmental Robustness

At an IoU threshold of 0.1, aggregate F1-scores remained relatively consistent across the tested environmental conditions:

| Condition | F1-Score |
|---|---:|
| Original | 0.437 |
| Dark | 0.427 |
| Low Contrast | 0.423 |
| Blurred | 0.432 |
| Noisy | 0.443 |

These results suggest that the model's aggregate detection performance changed only modestly under the tested transformations. However, the relatively small evaluation sample limits broader conclusions about robustness.

### 3. Explainable AI Analysis

Grad-CAM visualizations revealed variation in activation patterns across object categories and environmental conditions.

- Some car predictions showed activation around the object and its surrounding context.
- Truck and bus predictions sometimes showed more concentrated activation on the detected object.
- Dark and distant scenes often produced weaker or less visually apparent activation.
- Activation patterns varied considerably between individual predictions.

These visualizations provide an additional way to investigate model behavior, but do not establish exactly how the model makes its decisions.

## Limitations

Several limitations should be considered when interpreting these results:

- **Limited Evaluation Sample:** Experiments were conducted on relatively small image subsets, with 20 images per condition. Results may not generalize to the full BDD100K dataset or other driving environments.
- **Class Imbalance:** Object categories were not equally represented, which may have influenced differences in detection performance.
- **Localization Challenges:** The substantial performance decrease at an IoU threshold of 0.5 suggests that accurate bounding-box localization remains a challenge.
- **Controlled Environmental Conditions:** Blur, darkness, low contrast, and noise were introduced through image transformations. These conditions may not fully represent the complexity of real-world driving environments.
- **Grad-CAM Interpretability:** Grad-CAM provides approximate visual explanations of model activations, not definitive evidence of the features or reasoning responsible for a prediction.
- **Single Model Evaluation:** Only YOLOv8n was evaluated, so the findings cannot establish how other object detection architectures would perform under the same conditions.

These limitations highlight the need for larger evaluation datasets, additional model comparisons, and further investigation into the relationship between detection performance and model interpretability.

## Future Work

Potential extensions of this project include:

- **Expanded Evaluation:** Test additional images and object detection models to improve the breadth of performance comparisons.
- **Improved Localization:** Investigate methods to improve bounding-box accuracy, particularly at higher IoU thresholds.
- **Deeper Explainability Analysis:** Explore additional XAI techniques and compare their explanations with Grad-CAM visualizations.
- **Real-World Robustness:** Evaluate model performance on a wider range of challenging driving conditions.

## Repository Structure

```text
autonomous-driving-xai/
│
├── data/
│   ├── data/                      # Driving-scene images
│   └── environmental_tests/       # Environmentally transformed samples
│
├── results/
│   ├── baseline_metrics_iou01.csv
│   ├── baseline_metrics_iou05.csv
│   ├── environmental/              # Environmental evaluation results
│   ├── environmental_gradcam/      # Environmental Grad-CAM results
│   ├── batch_gradcam/              # Batch Grad-CAM outputs and metrics
|   └── phase5/
|       ├── figures/                    # Phase 5 visualizations
|       ├── master_detection_metrics.csv
|       ├── master_gradcam_metrics.csv
|       └── environmental_comparison.csv                     # Consolidated datasets and analysis
│
├── src/
│   ├── environmental_testing.py
│   ├── evaluate_environment.py
│   ├── evaluate_gradcam_correctness.py
│   ├── batch_gradcam.py
│   ├── gradcam.py
│   ├── phase5_consolidate.py
│   ├── phase5_visualizations.py
│   └── ...                         # Additional analysis and utility scripts
│
├── README.md
└── yolov8n.pt                      # YOLOv8n model weights
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/SahiSreekant/autonomous-driving-xai.git
cd autonomous-driving-xai
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows (Git Bash):**
```bash
source .venv/Scripts/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```
## Dataset Access

This project uses the [BDD100K dataset](https://huggingface.co/datasets/dgural/bdd100k), accessed through Hugging Face.

The dataset contains diverse driving-scene images captured under different lighting and environmental conditions.

- **Source:** [Hugging Face – dgural/bdd100k](https://huggingface.co/datasets/dgural/bdd100k)
- **Images downloaded:** 10,000
- **Image resolution:** 1280 × 720

The dataset was accessed using the Hugging Face `datasets` library, with selected images downloaded for local evaluation.
### Downloading the Dataset

After installing the dependencies, download the images using the included script:

```bash
python src/download_images.py
```

The script uses `huggingface_hub` to download JPG images from the `dgural/bdd100k` repository and stores them locally in the `data/` directory.

**Note:** The dataset is downloaded separately and is not stored directly in this GitHub repository.

## How to Run the Project

The project is organized into five phases, progressing from initial model setup to performance evaluation and explainability analysis.

### Phase 1: Dataset and Model Setup
Inspect the dataset, explore annotations, and verify the YOLOv8n model.

```bash
python src/inspect_dataset.py
python src/inspect_annotations.py
python src/test_model.py
```

### Phase 2: Baseline Object Detection
Evaluate object detection performance on original driving-scene images.

```bash
python src/evaluate_one.py
```

### Phase 3: Environmental Robustness Testing
Generate environmental transformations and evaluate model performance under different conditions.

```bash
python src/environmental_testing.py
python src/evaluate_environment.py
python src/compare_environment.py
python src/analyze_environment.py
```

### Phase 4: Explainable AI Analysis
Generate Grad-CAM visualizations and evaluate model activation patterns.

```bash
python src/gradcam.py
python src/batch_gradcam.py
python src/evaluate_gradcam_correctness.py
python src/create_gradcam_comparison.py
```

### Phase 5: Results Consolidation and Visualization
Combine experimental metrics and generate summary visualizations.

```bash
python src/phase5_consolidate.py
python src/phase5_visualizations.py
```

**Note:** Some scripts depend on outputs generated by earlier phases. Run the workflow in sequence and ensure the dataset and model weights are available before starting.