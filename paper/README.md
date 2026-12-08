# Paper resources

This directory is the editable home for the Dream-Shield-Duo paper.
[`manuscript.md`](manuscript.md) is the source-of-truth manuscript,
[`main.tex`](main.tex) is the fully typeset two-column LaTeX version, and
[`build_paper.py`](build_paper.py) generates two-column PDF and DOCX reading
copies. The layout follows the supplied paper's centered title and author
block, full-width abstract and keywords, two-column body, numbered sections,
figures, tables, and references without borrowing its event branding or
unprovided author affiliations. The project files linked below remain
authoritative for experimental methods and results.

## Formats

```bash
cd paper
python -m pip install -r requirements.txt
python build_paper.py
```

## Verification and evidence

Run the repository's evidence tests with:

```bash
python -m unittest discover -s tests -v
```

The tests verify the key reported accuracy, routing, processing-unit and
model-cost values against committed CSV outputs and confirm that every
benchmark run has prediction and log artifacts. They also check that the
final PDF and DOCX deliverables exist. These tests do not regenerate trained
models or claim external validation; the source data remain committed under
`results/` and the linked benchmark notebooks.

## Repeated multi-model benchmark

`scripts/multimodel_benchmark.py` adds a from-scratch comparison across
ResNet-18, ResNet-50, EfficientNet-B0, and MobileNetV3-Small. It uses the same
RGB, 4-band and 13-band inputs, the same random and west-to-east splits, and
three seeds. It requires a CUDA GPU, torch/torchvision, rasterio and sklearn.
It writes predictions and logs under `results/multimodel_runs/`.

This protocol is intentionally separate from the existing TorchGeo ResNet-18
SSL4EO-S12 benchmark. It must not be combined with that benchmark until the
initialization and pretraining recipes are stated and matched consistently.

The build script writes `final_paper.pdf` and
`final_paper.docx`. The PDF renders display equations with
Matplotlib's mathematical typesetting; the DOCX retains readable text
expressions. `main.tex` remains the fully typeset, numbered LaTeX source.
To compile it from this directory, run `pdflatex main.tex`, `bibtex main`,
then `pdflatex main.tex` twice. The formatter does not recompute experiment
results. Affiliation details should be added only after the authors confirm
them.

## Authorship and status

The manuscript author line is **Herlea Alexia-Ioana and Mociar Maria**. No
affiliations are listed yet. No AI assistant is listed as an author,
contributor, or acknowledger.

This is a research manuscript prepared for review. The numerical
summary below is transcribed from committed repository results. Citations marked
as pending need source details before a final submission. Results are limited to
the reported EuroSAT experiments; the west/east split is an internal proxy, not
independent external geographic validation.

## Source of truth

| Material | Authoritative source | Use |
|---|---|---|
| Benchmark design and model training | [`notebooks/01_fair_benchmark.ipynb`](../notebooks/01_fair_benchmark.ipynb) | Data splits, band sets, model initialization, training and evaluation |
| Adaptive routing experiments | [`notebooks/02_routing.ipynb`](../notebooks/02_routing.ipynb), [`notebooks/05_robustness_routing.ipynb`](../notebooks/05_robustness_routing.ipynb) | Two-stage routing and validation-subset robustness |
| Current recommendation rule | [`notebooks/03_decision_rule.ipynb`](../notebooks/03_decision_rule.ipynb), [`scripts/recommend.py`](../scripts/recommend.py) | Class-wise recall constraints and analytical PU selection |
| Paper plots | [`notebooks/04_paper_figures.ipynb`](../notebooks/04_paper_figures.ipynb) | Existing figures in `figures/` |
| Primary benchmark summary | [`results/results_summary.csv`](../results/results_summary.csv) | Mean accuracy, across-seed accuracy SD, and macro-F1 |
| Decision candidates and class-wise recalls | [`results/decision/configurations.csv`](../results/decision/configurations.csv), [`results/decision/decision_table.csv`](../results/decision/decision_table.csv), [`results/decision/frontier.csv`](../results/decision/frontier.csv) | Candidate costs, metrics, and current decision outcomes |
| Routing results | [`results/routing/`](../results/routing/) | Routing accuracy, rates, recovery and error overlap |
| Cost estimates | [`results/cost/cost_single_models.csv`](../results/cost/cost_single_models.csv), [`results/cost/cost_two_stage.csv`](../results/cost/cost_two_stage.csv), [`scripts/measure_cost.py`](../scripts/measure_cost.py) | GMAC, storage, CPU timing and analytical Sentinel Hub PU estimates |
| Robustness results | [`results/robustness/`](../results/robustness/) | Sensitivity to validation subsets |
| Project presentation | [`documentation/Dream Shield Duo Ideathon.pptx`](../documentation/Dream%20Shield%20Duo%20Ideathon.pptx) | Background and project history; not a source for final empirical claims |

`results/` is the primary store for committed numeric results. CSVs under
`paper/tables/` and images under `paper/figures/` are presentation artifacts;
refresh them from the notebooks before publication if the results change. The
presentation includes early cost/accuracy claims that do not match the final
CSV results and must not be quoted as measured findings.

## Existing paper figures

| File | Description |
|---|---|
| [`figures/fig1_accuracy_by_bands.png`](figures/fig1_accuracy_by_bands.png) | Accuracy across spectral-band configurations and splits |
| [`figures/fig2_per_class_recall.png`](figures/fig2_per_class_recall.png) | Class-wise recall comparison |
| [`figures/fig3_accuracy_vs_cost.png`](figures/fig3_accuracy_vs_cost.png) | Accuracy and analytical data-cost comparison |

## Existing paper tables

| File | Description |
|---|---|
| [`tables/table1_accuracy.csv`](tables/table1_accuracy.csv) | Accuracy, macro-F1 and across-seed variation |
| [`tables/table2_mcnemar.csv`](tables/table2_mcnemar.csv) | Per-seed paired comparison detail |
| [`tables/table2_mcnemar_summary.csv`](tables/table2_mcnemar_summary.csv) | Aggregate paired comparison summary |
| [`tables/table3_per_class_recall.csv`](tables/table3_per_class_recall.csv) | Mean class-wise recall by split and band set |
| [`tables/table4_error_overlap.csv`](tables/table4_error_overlap.csv) | Error overlap between band configurations |
| [`tables/table5_routing.csv`](tables/table5_routing.csv) | Routing strategy results |
| [`tables/table6_cost.csv`](tables/table6_cost.csv) | Model compute, storage and PU estimates |
| [`tables/table7_pairwise_band_gains.csv`](tables/table7_pairwise_band_gains.csv) | Paired accuracy gains and disagreement counts between RGB, 4-band and 13-band |
| [`tables/table8_operating_recommendations.csv`](tables/table8_operating_recommendations.csv) | Reproduced all-class operating recommendations by split and recall target |

## Interpretation and caveats

- Accuracy standard deviations are across the three training seeds, not
  confidence intervals.
- PU values are analytical estimates under the Sentinel Hub formula in
  `scripts/measure_cost.py`, not measured live usage or a billed amount.
- GMAC and storage are reported as separate measures. Integration effort is not
  quantified, and the repository does not implement a general weighted
  multi-cost optimizer.
- The CPU timing values are a local microbenchmark and should not be treated as
  generalizable latency.
- The repository does not contain independent geographic test data. The
  per-class west-to-east EuroSAT split is only an internal geographic-shift
  proxy.
- The committed feasibility table applies constraints to worst-seed metrics
  from the benchmark test splits. Its recommendations are descriptive for
  these splits, not unbiased deployment-selection estimates; deployment
  selection should use validation data and preserve an untouched test set.
- The routing notebook fixes the requested test routing fraction by ranking
  the test-set scores. For deployment, calibrate a fixed threshold on
  validation data and report the resulting realized test routing fraction.
- The separate summer-project repository may be mentioned only as optional
  motivation, not as the empirical source for this study:
  [Land-cover-classification-ROSPIN-Summer-School](https://github.com/DariusSasarman/Land-cover-classification-ROSPIN-Summer-School).
