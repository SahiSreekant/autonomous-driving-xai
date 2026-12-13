import csv
import os
from collections import defaultdict

def analyze_environment(input_file, output_file):

    results = defaultdict(
        lambda: {"TP": 0, "FP": 0, "FN": 0}
    )

    with open(input_file, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            key = (row["Condition"], row["Class"])

            results[key]["TP"] += int(row["TP"])
            results[key]["FP"] += int(row["FP"])
            results[key]["FN"] += int(row["FN"])

    os.makedirs("results/environmental", exist_ok=True)

    with open(output_file, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Condition",
            "Class",
            "TP",
            "FP",
            "FN",
            "Precision",
            "Recall",
            "F1"
        ])

        for (condition, class_name), counts in sorted(results.items()):

            tp = counts["TP"]
            fp = counts["FP"]
            fn = counts["FN"]

            precision = tp / (tp + fp) if tp + fp > 0 else 0
            recall = tp / (tp + fn) if tp + fn > 0 else 0

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall > 0 else 0
            )

            writer.writerow([
                condition,
                class_name,
                tp,
                fp,
                fn,
                round(precision, 4),
                round(recall, 4),
                round(f1, 4)
            ])

    print(f"Analysis saved to {output_file}")

if __name__ == "__main__":

    analyze_environment(
        "results/environmental/environmental_metrics_iou05.csv",
        "results/environmental/summary_iou05.csv"
    )

    analyze_environment(
        "results/environmental/environmental_metrics_iou01.csv",
        "results/environmental/summary_iou01.csv"
    )

