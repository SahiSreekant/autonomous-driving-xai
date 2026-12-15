
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
PHASE5_DIR = os.path.join(RESULTS_DIR, "phase5")

FIGURES_DIR = os.path.join(PHASE5_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

detection = pd.read_csv(
    os.path.join(PHASE5_DIR, "master_detection_metrics.csv")
)

gradcam = pd.read_csv(
    os.path.join(PHASE5_DIR, "master_gradcam_metrics.csv")
)

# --------------------------------------------------
# 2. Helper functions
# --------------------------------------------------

def pooled_metrics(df):
    """Calculate metrics from pooled TP, FP and FN."""

    tp = df["TP"].sum()
    fp = df["FP"].sum()
    fn = df["FN"].sum()

    precision = tp / (tp + fp) if tp + fp > 0 else np.nan
    recall = tp / (tp + fn) if tp + fn > 0 else np.nan

    if pd.notna(precision) and pd.notna(recall):
        total = precision + recall
        f1 = 2 * precision * recall / total if total > 0 else np.nan
    else:
        f1 = np.nan

    return pd.Series({
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# --------------------------------------------------
# 3. Prepare detection data
# --------------------------------------------------

detection["condition"] = (
    detection["condition"].fillna("baseline").str.strip().str.lower()
)

detection["class"] = detection["class"].str.strip().str.lower()

baseline = detection[
    detection["experiment"] == "baseline"
].copy()

environmental = detection[
    detection["experiment"] == "environmental"
].copy()

# --------------------------------------------------
# 4. Figure 1: Baseline F1 comparison
# --------------------------------------------------

baseline_results = baseline.groupby(
    ["iou_threshold", "class"]
).apply(
    pooled_metrics,
    include_groups=False
).reset_index()

baseline_pivot = baseline_results.pivot(
    index="class",
    columns="iou_threshold",
    values="F1"
)

ax = baseline_pivot.plot(
    kind="bar",
    figsize=(10, 6),
    width=0.8
)

ax.set_title("Baseline Object Detection Performance")
ax.set_xlabel("Object Class")
ax.set_ylabel("F1 Score")
ax.set_ylim(0, 1)
ax.legend(title="IoU Threshold")
ax.grid(axis="y", alpha=0.3)

save_figure("figure1_baseline_f1.png")


# --------------------------------------------------
# 5. Figure 2: Environmental F1 comparison
# --------------------------------------------------

environmental_results = environmental.groupby(
    ["condition", "iou_threshold"]
).apply(
    pooled_metrics,
    include_groups=False
).reset_index()

condition_order = [
    "original",
    "dark",
    "low_contrast",
    "blurred",
    "noisy"
]
print("Environmental condition labels:")
print(sorted(environmental_results["condition"].dropna().unique()))

environmental_results["condition"] = pd.Categorical(
    environmental_results["condition"],
    categories=condition_order,
    ordered=True
)

environmental_results = environmental_results.sort_values(
    "condition"
)

environmental_pivot = environmental_results.pivot(
    index="condition",
    columns="iou_threshold",
    values="F1"
)

ax = environmental_pivot.plot(
    kind="bar",
    figsize=(10, 6),
    width=0.8
)

ax.set_title("Environmental Robustness: F1 Comparison")
ax.set_xlabel("Environmental Condition")
ax.set_ylabel("F1 Score")
ax.set_ylim(0, 1)
ax.legend(title="IoU Threshold")
ax.grid(axis="y", alpha=0.3)

save_figure("figure2_environmental_f1.png")


# --------------------------------------------------
# 6. Figure 3: Environmental precision and recall
# --------------------------------------------------

for iou in [0.1, 0.5]:

    subset = environmental_results[
        environmental_results["iou_threshold"] == iou
    ]

    plot_data = subset.set_index("condition")[
        ["Precision", "Recall"]
    ]

    ax = plot_data.plot(
        kind="bar",
        figsize=(10, 6),
        width=0.8
    )

    ax.set_title(
        f"Environmental Precision and Recall (IoU {iou})"
    )
    ax.set_xlabel("Environmental Condition")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(title="Metric")
    ax.grid(axis="y", alpha=0.3)

    save_figure(f"figure3_precision_recall_iou{iou}.png")


# --------------------------------------------------
# 7. Figure 4: Class-level environmental performance
# --------------------------------------------------

class_results = environmental.groupby(
    ["condition", "iou_threshold", "class"]
).apply(
    pooled_metrics,
    include_groups=False
).reset_index()

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for ax, iou in zip(axes, [0.1, 0.5]):

    subset = class_results[
        class_results["iou_threshold"] == iou
    ]

    pivot = subset.pivot(
        index="class",
        columns="condition",
        values="F1"
    )

    pivot = pivot.reindex(columns=condition_order)

    image = ax.imshow(
        pivot.values,
        aspect="auto",
        vmin=0,
        vmax=1
    )

    ax.set_title(f"IoU {iou}")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(
        pivot.columns,
        rotation=35,
        ha="right"
    )
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    fig.colorbar(image, ax=ax, label="F1 Score")

fig.suptitle("Environmental Performance by Object Class")

save_figure("figure4_class_environmental_heatmap.png")


# --------------------------------------------------
# 8. Figure 5: Grad-CAM activation distribution
# --------------------------------------------------

gradcam_environmental = gradcam[
    gradcam["record_type"] == "environmental"
].copy()

gradcam_environmental["condition"] = (
    gradcam_environmental["condition"]
    .str.strip()
    .str.lower()
)

activation_column = "inside_activation_percentage"

gradcam_environmental[activation_column] = pd.to_numeric(
    gradcam_environmental[activation_column],
    errors="coerce"
)

activation_data = []

for condition in condition_order:

    values = gradcam_environmental.loc[
        gradcam_environmental["condition"] == condition,
        activation_column
    ].dropna()

    activation_data.append(values)

plt.figure(figsize=(10, 6))

plt.boxplot(
    activation_data,
    tick_labels=condition_order
)

plt.title("Grad-CAM Activation Distribution by Condition")
plt.xlabel("Environmental Condition")
plt.ylabel("Activation Inside Predicted Bounding Box (%)")
plt.grid(axis="y", alpha=0.3)

save_figure("figure5_gradcam_activation.png")


# --------------------------------------------------
# 9. Completion
# --------------------------------------------------

print("\nPHASE 5 VISUALIZATIONS COMPLETE")

print("\nFigures saved in:")
print(FIGURES_DIR)

for filename in sorted(os.listdir(FIGURES_DIR)):
    print(filename)
