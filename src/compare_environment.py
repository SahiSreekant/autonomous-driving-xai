import csv
import os
from collections import defaultdict
import matplotlib.pyplot as plt

def load_results(input_file):

    results = defaultdict(
        lambda: {"TP": 0, "FP": 0, "FN": 0}
    )

    with open(input_file, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            condition = row["Condition"]

            results[condition]["TP"] += int(row["TP"])
            results[condition]["FP"] += int(row["FP"])
            results[condition]["FN"] += int(row["FN"])

    return results

def calculate_overall_metrics(results):

    summary = {}

    for condition, counts in results.items():

        tp = counts["TP"]
        fp = counts["FP"]
        fn = counts["FN"]

        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0
        )

        summary[condition] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": precision,
            "Recall": recall,
            "F1": f1
        }

    return summary

def export_comparison(summary, output_file):

    with open(output_file, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Condition",
            "TP",
            "FP",
            "FN",
            "Precision",
            "Recall",
            "F1"
        ])

        for condition, metrics in summary.items():

            writer.writerow([
                condition,
                metrics["TP"],
                metrics["FP"],
                metrics["FN"],
                round(metrics["Precision"], 4),
                round(metrics["Recall"], 4),
                round(metrics["F1"], 4)
            ])

def plot_comparison(summary, threshold):

    conditions = list(summary.keys())

    precision = [
        summary[c]["Precision"] for c in conditions
    ]

    recall = [
        summary[c]["Recall"] for c in conditions
    ]

    f1 = [
        summary[c]["F1"] for c in conditions
    ]

    x = range(len(conditions))
    width = 0.25

    plt.figure(figsize=(11, 6))

    plt.bar(
        [i - width for i in x],
        precision,
        width,
        label="Precision"
    )

    plt.bar(
        x,
        recall,
        width,
        label="Recall"
    )

    plt.bar(
        [i + width for i in x],
        f1,
        width,
        label="F1 Score"
    )

    plt.xticks(x, conditions)

    plt.ylabel("Score")
    plt.xlabel("Environmental Condition")

    plt.title(
        f"YOLOv8n Environmental Performance (IoU 0.{threshold})"
    )

    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output_path = (
        f"results/environmental/environment_comparison_iou{threshold}.png"
    )

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Graph saved: {output_path}")


def main():

    os.makedirs("results/environmental", exist_ok=True)

    for threshold in ["01", "05"]:

        input_file = (
            f"results/environmental/environmental_metrics_iou{threshold}.csv"
        )

        output_file = (
            f"results/environmental/overall_comparison_iou{threshold}.csv"
        )

        results = load_results(input_file)

        summary = calculate_overall_metrics(results)

        export_comparison(summary, output_file)

        plot_comparison(summary, threshold)

        print(f"\nIoU 0.{threshold} Results:")

        for condition, metrics in summary.items():

            print(
                f"{condition}: "
                f"Precision={metrics['Precision']:.4f}, "
                f"Recall={metrics['Recall']:.4f}, "
                f"F1={metrics['F1']:.4f}"
            )

        print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()

