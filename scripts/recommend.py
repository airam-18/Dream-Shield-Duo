"""Recommend the cheapest Sentinel-2 band configuration for a land-cover project.

Reads results/decision/configurations.csv (produced by notebooks/03_decision_rule.ipynb) and returns
the configuration with the lowest data cost whose worst-seed test recall meets the target for every
requested class (and, optionally, whose worst-seed overall accuracy meets a minimum).

Examples:
    python scripts/recommend.py --classes Forest River SeaLake --min-recall 0.97 --region new
    python scripts/recommend.py --profile agriculture --min-recall 0.95 --region familiar
    python scripts/recommend.py --min-accuracy 0.99 --region familiar
    python scripts/recommend.py --list
"""
import argparse
import csv
import os
import sys

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "decision", "configurations.csv")
CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
PROFILES = {
    "water-forest": ["Forest", "River", "SeaLake"],
    "agriculture": ["AnnualCrop", "PermanentCrop", "Pasture", "HerbaceousVegetation"],
    "urban": ["Residential", "Industrial", "Highway"],
    "all": CLASSES,
}


def load_configurations(path=CONFIG_PATH):
    if not os.path.exists(path):
        sys.exit(f"Not found: {path}\nRun notebooks/03_decision_rule.ipynb first.")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k.startswith("recall_") or k in ("data_cost_vs_13band", "accuracy_mean", "accuracy_worst_seed",
                                                "pu_per_1000_patches", "routing_rate", "bands_requested"):
                r[k] = float(v)
    return rows


def recommend(rows, classes, min_recall, region, min_accuracy=None):
    candidates = [r for r in rows if r["region"] == region]
    feasible = [r for r in candidates
                if all(r[f"recall_{c}"] >= min_recall for c in classes)
                and (min_accuracy is None or r["accuracy_worst_seed"] >= min_accuracy)]
    feasible.sort(key=lambda r: (r["data_cost_vs_13band"], -r["accuracy_worst_seed"]))
    best_recall = {c: max(r[f"recall_{c}"] for r in candidates) for c in classes}
    best_accuracy = max(r["accuracy_worst_seed"] for r in candidates)
    return feasible, best_recall, best_accuracy


def main():
    p = argparse.ArgumentParser(description="Cheapest Sentinel-2 band configuration meeting per-class recall targets.")
    who = p.add_mutually_exclusive_group()
    who.add_argument("--classes", nargs="+", choices=CLASSES, help="classes the project needs")
    who.add_argument("--profile", choices=sorted(PROFILES), help="predefined set of classes")
    p.add_argument("--min-recall", type=float, default=0.0, help="minimum worst-seed recall for each class (0-1)")
    p.add_argument("--min-accuracy", type=float, default=None, help="minimum worst-seed overall accuracy (0-1)")
    p.add_argument("--region", choices=["familiar", "new"], default="familiar",
                   help="familiar: like the training regions (random split); new: unseen region (west/east split)")
    p.add_argument("--top", type=int, default=3, help="number of alternatives to show")
    p.add_argument("--list", action="store_true", help="list all configurations for the region and exit")
    a = p.parse_args()

    rows = load_configurations()
    if a.list:
        for r in sorted((r for r in rows if r["region"] == a.region), key=lambda r: r["data_cost_vs_13band"]):
            print(f"{r['config']:34s} cost {100 * r['data_cost_vs_13band']:5.1f}% of 13-band   "
                  f"accuracy {100 * r['accuracy_mean']:.2f}% (worst seed {100 * r['accuracy_worst_seed']:.2f}%)")
        return

    classes = a.classes or PROFILES.get(a.profile) or CLASSES
    feasible, best_recall, best_accuracy = recommend(rows, classes, a.min_recall, a.region, a.min_accuracy)

    print(f"Region: {a.region} | classes: {', '.join(classes)} | min recall: {a.min_recall:.2f}"
          + (f" | min accuracy: {a.min_accuracy:.2f}" if a.min_accuracy is not None else ""))
    if not feasible:
        print("\nNo configuration meets these targets.")
        short = {c: v for c, v in best_recall.items() if v < a.min_recall}
        for c, v in short.items():
            print(f"  best achievable recall for {c}: {100 * v:.2f}%")
        if a.min_accuracy is not None and best_accuracy < a.min_accuracy:
            print(f"  best achievable overall accuracy: {100 * best_accuracy:.2f}%")
        sys.exit(1)

    best = feasible[0]
    print(f"\nRecommended: {best['config']}")
    print(f"  data cost: {100 * best['data_cost_vs_13band']:.1f}% of a 13-band request "
          f"({best['pu_per_1000_patches']:.2f} processing units per 1000 patches)")
    print(f"  overall accuracy: {100 * best['accuracy_mean']:.2f}% (worst seed {100 * best['accuracy_worst_seed']:.2f}%)")
    print("  worst-seed recall: " + ", ".join(f"{c} {100 * best[f'recall_{c}']:.1f}%" for c in classes))
    if len(feasible) > 1:
        print("\nAlternatives (next cheapest):")
        for r in feasible[1:1 + a.top]:
            print(f"  {r['config']:34s} cost {100 * r['data_cost_vs_13band']:5.1f}%   accuracy {100 * r['accuracy_mean']:.2f}%")


if __name__ == "__main__":
    main()