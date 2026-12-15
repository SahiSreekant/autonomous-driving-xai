
import os
import pandas as pd


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

print("PROJECT DIRECTORY:", PROJECT_DIR)
print("RESULTS DIRECTORY:", RESULTS_DIR)

print("\nDoes results folder exist?", os.path.exists(RESULTS_DIR))

if os.path.exists(RESULTS_DIR):
    print("\nFiles inside results:")
    print(os.listdir(RESULTS_DIR))

print("\nEnvironmental folder contents:")
print(os.listdir(os.path.join(RESULTS_DIR, "environmental")))

OUTPUT_DIR = os.path.join(RESULTS_DIR, "phase5")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# 2. Helper function
# --------------------------------------------------

def load_detection_file(filename, iou, experiment):
    path = os.path.join(RESULTS_DIR, filename)
    df = pd.read_csv(path)

    # Standardize column names
    df.columns = df.columns.str.strip()

    if experiment == "baseline":
        df["Condition"] = "baseline"

    df = df.rename(columns={
        "Image": "image",
        "Class": "class",
        "Condition": "condition"
    })

    df["experiment"] = experiment
    df["iou_threshold"] = iou
    df["source_file"] = filename

    return df[[
        "experiment", "condition", "iou_threshold",
        "image", "class", "TP", "FP", "FN",
        "Precision", "Recall", "F1", "source_file"
    ]]


# --------------------------------------------------
# 3. Consolidate detection metrics
# --------------------------------------------------

detection_files = [
    ("baseline_metrics_iou01.csv", 0.1, "baseline"),
    ("baseline_metrics_iou05.csv", 0.5, "baseline"),

    ("environmental/environmental_metrics_iou01.csv", 0.1, "environmental"),
    ("environmental/environmental_metrics_iou05.csv", 0.5, "environmental")
]

detection_data = []

for filename, iou, experiment in detection_files:
    detection_data.append(
        load_detection_file(filename, iou, experiment)
    )

master_detection = pd.concat(
    detection_data, ignore_index=True
)

master_detection.to_csv(
    os.path.join(OUTPUT_DIR, "master_detection_metrics.csv"),
    index=False
)


# --------------------------------------------------
# 4. Consolidate Grad-CAM metrics
# --------------------------------------------------

gradcam_files = [
    ("batch_gradcam/gradcam_correctness.csv", "correctness"),
    ("environmental_gradcam/environmental_gradcam_metrics.csv", "environmental")
]

gradcam_data = []

for filename, record_type in gradcam_files:
    path = os.path.join(RESULTS_DIR, filename)
    df = pd.read_csv(path)

    df.columns = df.columns.str.strip()
    df["record_type"] = record_type
    df["source_file"] = filename

    gradcam_data.append(df)

master_gradcam = pd.concat(
    gradcam_data,
    ignore_index=True,
    sort=False
)

master_gradcam.to_csv(
    os.path.join(OUTPUT_DIR, "master_gradcam_metrics.csv"),
    index=False
)


# --------------------------------------------------
# 5. Generate environmental comparison
# --------------------------------------------------

environmental = master_detection[
    master_detection["experiment"] == "environmental"
].copy()

# Aggregate TP, FP and FN before calculating metrics
grouped = environmental.groupby(
    ["condition", "iou_threshold", "class"]
)[["TP", "FP", "FN"]].sum().reset_index()


def calculate_metrics(df):
    df["Precision"] = (
        df["TP"] / (df["TP"] + df["FP"])
    ).fillna(0)

    df["Recall"] = (
        df["TP"] / (df["TP"] + df["FN"])
    ).fillna(0)

    denominator = df["Precision"] + df["Recall"]

    df["F1"] = (
        2 * df["Precision"] * df["Recall"]
        / denominator
    ).fillna(0)

    return df


grouped = calculate_metrics(grouped)

# Add overall results across all six classes
overall = environmental.groupby(
    ["condition", "iou_threshold"]
)[["TP", "FP", "FN"]].sum().reset_index()

overall["class"] = "all_classes"
overall = calculate_metrics(overall)

environmental_comparison = pd.concat(
    [grouped, overall],
    ignore_index=True
)

environmental_comparison.to_csv(
    os.path.join(OUTPUT_DIR, "environmental_comparison.csv"),
    index=False
)


# --------------------------------------------------
# 6. Print results
# --------------------------------------------------

print("\nPHASE 5 CONSOLIDATION COMPLETE")

print("\nMaster detection dataset:")
print(master_detection.shape)

print("\nMaster Grad-CAM dataset:")
print(master_gradcam.shape)

print("\nEnvironmental comparison:")
print(environmental_comparison.shape)

print("\nFiles saved in:", OUTPUT_DIR)
