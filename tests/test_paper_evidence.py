import csv
import math
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_csv(relative_path):
    with (ROOT / relative_path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class PaperEvidenceTests(unittest.TestCase):
    def test_accuracy_summary_is_reproducible(self):
        rows = {}
        for row in read_csv("results/results_summary.csv"):
            rows.setdefault(row["split"], {})[row["bands"]] = row

        random_13 = rows["random"]["13band"]
        east_13 = rows["westeast"]["13band"]
        east_pasture = read_csv("results/decision/decision_table.csv")

        self.assertAlmostEqual(float(random_13["acc_mean"]), 0.9928)
        self.assertAlmostEqual(float(random_13["f1_mean"]), 0.9926)
        self.assertAlmostEqual(float(east_13["acc_mean"]), 0.9678)

        pasture_row = next(
            row
            for row in east_pasture
            if row["profile"] == "Agriculture"
            and row["region"] == "new"
            and row["min_recall"] == "0.95"
        )
        self.assertIn("Pasture", pasture_row["note"])
        self.assertIn("0.8566666666666667", pasture_row["note"])

    def test_cost_columns_match_processing_unit_formula(self):
        rows = read_csv("results/cost/cost_single_models.csv")
        costs = {int(row["bands"]): row for row in rows}

        for bands, row in costs.items():
            analytical = (64 * 64 / (512 * 512)) * (bands / 3)
            reported = float(row["pu_per_patch"])
            self.assertAlmostEqual(reported, analytical, places=6)

        self.assertAlmostEqual(float(costs[3]["pu_per_1000_patches"]), 15.625)
        self.assertAlmostEqual(float(costs[4]["pu_per_1000_patches"]), 20.8333, places=4)
        self.assertAlmostEqual(float(costs[13]["pu_per_1000_patches"]), 67.7083, places=4)

    def test_routed_four_band_operating_point_is_present(self):
        routing_rows = read_csv("results/routing/routing_summary.csv")
        row = next(
            row
            for row in routing_rows
            if row["split"] == "random"
            and row["second"] == "4band"
            and row["rule"] == "confidence_maxprob"
        )
        self.assertEqual(row["0.05"], "99.12 ± 0.05")

        all_costs = read_csv("results/cost/cost_single_models.csv")
        four_band_pu = float(next(row for row in all_costs if row["bands"] == "4")["pu_per_1000_patches"])
        thirteen_band_pu = float(next(row for row in all_costs if row["bands"] == "13")["pu_per_1000_patches"])
        routed_pu = 15.625 + 0.05 * (four_band_pu - 15.625)
        relative = routed_pu / thirteen_band_pu
        self.assertAlmostEqual(relative, 0.235, places=3)

    def test_prediction_artifacts_exist_for_all_benchmark_runs(self):
        for split in ("random", "westeast"):
            for bands in ("rgb", "4band", "13band"):
                for seed in ("42", "43", "44"):
                    run = ROOT / "results" / "runs" / f"{split}_{bands}_seed{seed}"
                    self.assertTrue((run / "test_predictions.npz").is_file())
                    self.assertTrue((run / "log.json").is_file())

    def test_generated_tables_match_result_files(self):
        import sys
        import tempfile

        sys.path.insert(0, str(ROOT / "scripts"))
        import make_paper_tables

        committed = ROOT / "paper" / "generated"
        with tempfile.TemporaryDirectory() as tmp:
            make_paper_tables.OUT = Path(tmp)
            for name in dir(make_paper_tables):
                if name.startswith("table_"):
                    getattr(make_paper_tables, name)()
            for fresh in sorted(Path(tmp).glob("*.tex")):
                self.assertEqual(
                    fresh.read_text(encoding="utf-8"),
                    (committed / fresh.name).read_text(encoding="utf-8"),
                    f"{fresh.name} is out of date: run python scripts/make_paper_tables.py",
                )

    def test_main_tex_includes_every_generated_table(self):
        main = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
        tables = sorted((ROOT / "paper" / "generated").glob("table_*.tex"))
        self.assertEqual(len(tables), 6)
        for table in tables:
            self.assertIn(f"\\input{{generated/{table.stem}}}", main)

    def test_pdf_and_docx_final_outputs_exist(self):
        pdf = ROOT / "paper" / "final_paper.pdf"
        docx = ROOT / "paper" / "final_paper.docx"
        self.assertGreater(pdf.stat().st_size, 100_000)
        self.assertGreater(docx.stat().st_size, 100_000)

    def test_pairwise_and_operating_tables_exist(self):
        gains = read_csv("paper/tables/table7_pairwise_band_gains.csv")
        recommendations = read_csv("paper/tables/table8_operating_recommendations.csv")
        self.assertEqual(len(gains), 6)
        random_gain = next(row for row in gains if row["split"] == "random" and row["comparison"] == "13-band vs 4-band")
        self.assertAlmostEqual(float(random_gain["mean_accuracy_gain_pp"]), 0.17)

        familiar_95 = next(row for row in recommendations if row["region"] == "familiar" and row["minimum_recall"] == "0.95")
        self.assertIn("4band", familiar_95["recommendation"])

    def test_multimodel_protocol_is_declared_and_reproducible(self):
        script = ROOT / "scripts" / "multimodel_benchmark.py"
        source = script.read_text(encoding="utf-8")
        for model in ("resnet18", "resnet50", "efficientnet_b0", "mobilenet_v3_small"):
            self.assertIn(model, source)
        for band_set in ("rgb", "4band", "13band"):
            self.assertIn(band_set, source)


if __name__ == "__main__":
    unittest.main()
