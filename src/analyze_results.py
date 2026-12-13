
import pandas as pd
import matplotlib.pyplot as plt

# Load both evaluation results
df_01 = pd.read_csv("results/baseline_metrics_iou01.csv")
df_05 = pd.read_csv("results/baseline_metrics_iou05.csv")


# Calculate dataset-level F1 scores
def get_f1(df):
    totals = df.groupby("Class")[["TP", "FP", "FN"]].sum()

    f1 = (2 * totals["TP"]) / (
        2 * totals["TP"] + totals["FP"] + totals["FN"]
    )

    return f1

f1_01 = get_f1(df_01)
f1_05 = get_f1(df_05)

# Combine results
comparison = pd.DataFrame({
    "IoU 0.1": f1_01,
    "IoU 0.5": f1_05
})

print("\nF1 Comparison:")
print(comparison.round(3))

# Create comparison plot
comparison.plot(kind="bar", figsize=(10, 6))

plt.title("YOLOv8n Performance at Different IoU Thresholds")
plt.xlabel("Object Class")
plt.ylabel("F1 Score")
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("results/iou_comparison.png")
plt.show()
