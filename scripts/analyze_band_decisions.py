"""Reproduce the paper's band-selection conclusions from committed predictions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
PAPER_TABLES = ROOT / "paper" / "tables"
CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


def load_run(split, band_set, seed):
    folder = RUNS / f"{split}_{band_set}_seed{seed}"
    predictions = np.load(folder / "test_predictions.npz")
    log = json.loads((folder / "log.json").read_text(encoding="utf-8"))
    return predictions["label"], predictions["prob"].argmax(axis=1), float(log["test_acc"])


def seed_accuracy(split, band_set):
    values = []
    for seed in (42, 43, 44):
        _, _, accuracy = load_run(split, band_set, seed)
        values.append(accuracy)
    return np.array(values, dtype=np.float64)


def per_class_recall(split, band_set):
    recalls = []
    labels = None
    for seed in (42, 43, 44):
        truth, prediction, _ = load_run(split, band_set, seed)
        if labels is None:
            labels = truth
        row = []
        for class_id in range(len(CLASSES)):
            support = truth == class_id
            row.append(float(np.mean(prediction[support] == class_id)))
        recalls.append(row)
    return np.array(recalls)


def mcnemar_counts(split, first, second):
    counts = np.zeros(4, dtype=np.int64)
    for seed in (42, 43, 44):
        truth_a, pred_a, _ = load_run(split, first, seed)
        truth_b, pred_b, _ = load_run(split, second, seed)
        if not np.array_equal(truth_a, truth_b):
            raise ValueError(f"Mismatched test labels for {split}/{first}/{second}")
        both_correct = (pred_a == truth_a) & (pred_b == truth_b)
        only_a = (pred_a == truth_a) & (pred_b != truth_b)
        only_b = (pred_a != truth_a) & (pred_b == truth_b)
        neither = (pred_a != truth_a) & (pred_b != truth_b)
        counts += [
            np.sum(both_correct),
            np.sum(only_a),
            np.sum(only_b),
            np.sum(neither),
        ]
    return counts


def write_pairwise_table():
    rows = []
    band_names = {"rgb": "RGB", "4band": "4-band", "13band": "13-band"}
    comparisons = (
        ("4band", "rgb", "4-band vs RGB"),
        ("13band", "rgb", "13-band vs RGB"),
        ("13band", "4band", "13-band vs 4-band"),
    )
    for split in ("random", "westeast"):
        for first, second, label in comparisons:
            gains = seed_accuracy(split, first) - seed_accuracy(split, second)
            counts = mcnemar_counts(split, first, second)
            rows.append(
                {
                    "split": split,
                    "comparison": label,
                    "mean_accuracy_gain_pp": f"{gains.mean() * 100:.2f}",
                    "minimum_seed_gain_pp": f"{gains.min() * 100:.2f}",
                    "maximum_seed_gain_pp": f"{gains.max() * 100:.2f}",
                    "only_first_correct": int(counts[1]),
                    "only_second_correct": int(counts[2]),
                }
            )
    with (PAPER_TABLES / "table7_pairwise_band_gains.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_reliability_table():
    rows = []
    source = ROOT / "results" / "decision" / "decision_table.csv"
    with source.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["profile"] != "All classes":
                continue
            rows.append(
                {
                    "region": row["region"],
                    "minimum_recall": row["min_recall"],
                    "recommendation": row["recommendation"],
                    "accuracy_mean": row["accuracy_mean"],
                    "data_cost_vs_13band": row["data_cost_vs_13band"],
                    "status": row["note"],
                }
            )
    with (PAPER_TABLES / "table8_operating_recommendations.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    pairwise = write_pairwise_table()
    recommendations = write_reliability_table()
    if args.json:
        print(json.dumps({"pairwise": pairwise, "recommendations": recommendations}, indent=2))
    else:
        print("Wrote table7_pairwise_band_gains.csv")
        print("Wrote table8_operating_recommendations.csv")


if __name__ == "__main__":
    main()
