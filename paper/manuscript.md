# When Are Additional Sentinel-2 Bands Worth Their Cost? A Reliability-First Decision Framework and EuroSAT Case Study

**Herlea Alexia-Ioana and Mociar Maria**

## Abstract

Multispectral satellite imagery offers additional spectral information, but
acquiring and processing more bands can increase operational costs. This paper
frames spectral-band selection as a reliability-first decision: first require
that a configuration meets project-defined performance and robustness
constraints; then compare feasible configurations across measured cost
dimensions. If a single recommendation is necessary, any scalar trade-off
should use declared weights and sensitivity analysis. We distinguish this
general framework from the narrower decision rule currently implemented in the
Dream-Shield-Duo repository.

As an empirical case study, we compare RGB, four-band, and 13-band ResNet-18
classifiers on the 27,000-patch EuroSAT dataset. Across three seeds, 13 bands
achieve the highest mean accuracy on both the stratified random split and an
internal west-to-east split, while a confidence-routed RGB-to-four-band
configuration reaches 99.12% mean accuracy on the random split at an estimated
23.5% of the always-13-band analytical processing-unit cost. The west-to-east
split remains difficult: no tested configuration satisfies a 95% worst-seed
recall constraint for every class, with Pasture the limiting class and a best
recorded worst-seed recall of 85.7%. Processing-unit figures are analytical
estimates rather than live bills; compute and storage are reported separately,
and integration effort is not quantified. The results illustrate why
reliability constraints and the evaluation setting matter, but do not validate
a general multi-cost weighting system or establish external geographic
generalization.

## Keywords

Sentinel-2; multispectral imagery; land-cover classification; EuroSAT; spectral
bands; reliability; data cost; adaptive inference

## Nomenclature

| Term | Meaning |
|---|---|
| RGB | Three-band input using Sentinel-2 bands B04, B03 and B02 |
| 4-band | RGB plus near-infrared band B08 |
| 13-band | All 13 Sentinel-2 bands used in the experiment |
| PU | Sentinel Hub processing unit; here used only as an analytical data-cost estimate |
| GMAC | Giga multiply-accumulate operations per image |
| Macro-F1 | Unweighted mean of the per-class F1 scores |
| Worst-seed recall | Minimum observed class recall across the three training seeds |

## 1. Introduction

Sentinel-2 provides multispectral observations designed for land monitoring
and related operational services (Drusch et al., 2012). Its bands capture
different parts of the spectrum, and learned representations can use that
information for land-cover classification. EuroSAT is a benchmark dataset for
such classification, built from Sentinel-2 image patches across ten land-use
and land-cover classes (Helber et al., 2019). Residual networks provide a
widely used deep architecture for image recognition (He et al., 2016).

More input bands are not automatically preferable. The value of their
additional information must be considered alongside acquisition and processing
costs, model compute, storage, and the effort required to integrate a
configuration into an operational system. Moreover, a single aggregate
accuracy score can hide failures in particular classes or evaluation settings.
This motivates the research question: **When does the incremental value of
additional Sentinel-2 spectral bands justify their data, computation, and
integration costs?**

We propose a general reliability-first decision framework. A project first
defines acceptable performance and robustness constraints. Configurations
that fail those constraints are excluded. Feasible candidates are then
compared on a Pareto frontier of measured cost dimensions, without assuming
that unlike costs can be collapsed into one number. If one option must be
selected, the decision-maker declares the weights used to combine costs and
checks whether the recommendation is sensitive to those weights.

The empirical repository implementation is narrower than this proposal. Its
current decision path filters candidate configurations by class-wise recall
and, optionally, accuracy, then minimizes analytical Sentinel Hub processing
units. It reports GMAC and storage separately; integration effort is not
measured. The implementation therefore does not constitute a validated,
weighted optimizer over all costs.

## 2. Methods and assessment

### 2.1 Dataset and evaluation splits

The case study uses the 27,000 EuroSAT all-band image patches, each represented
as a 64 by 64 pixel patch and assigned to one of ten classes. We evaluate two
70/15/15 train/validation/test partitions, repeated with seeds 42, 43 and 44:

1. **Random split:** a stratified random partition.
2. **West-to-east split:** within each class, samples are ordered by longitude;
   the western 70% is used for training, the next 15% for validation, and the
   eastern 15% for testing.

The second split is an internal EuroSAT proxy for geographic shift. It is not
an independent external-region test set and cannot establish generalization to
new locations.

### 2.2 Models and band configurations

We compare ResNet-18 classifiers initialized with TorchGeo's
`SENTINEL2_ALL_MOCO` weights. The three inputs are B04/B03/B02 (RGB), those
three bands plus B08 (four-band), and all 13 bands. The benchmark notebook
records a common training and evaluation recipe across configurations. Its
64 by 64 patches are resized to the 224 by 224 model input.

Accuracy and macro-F1 are summarized over the three seeds. The reported
standard deviations describe variation across these seeds; they are not
confidence intervals.

### 2.3 General decision framework

Let each candidate configuration have measured task performance and a vector
of operational costs. Define project-specific performance and robustness
constraints before selection. The feasible set contains only configurations
that satisfy all declared constraints. Among feasible configurations, retain
the candidates not dominated across measured cost dimensions: a candidate is
dominated if another feasible candidate is no worse on every measured cost and
strictly better on at least one.

If a project needs one recommendation, it may apply declared weights to the
cost dimensions, but it should report those weights and test whether reasonable
weight changes alter the selected option. Costs that have not been measured
should remain explicit unknowns rather than being silently assigned zero.

This description is a proposed decision framework, not a claim that the
repository implements its full multi-cost, weighted form.

### 2.4 Repository decision rule and cost accounting

The current Dream-Shield-Duo repository rule (Dream-Shield-Duo, n.d.) applies
class-wise recall constraints and can also apply an accuracy constraint.
Among candidates meeting the configured targets, it selects the option with
the lowest estimated PU cost. When no candidate meets the targets, the
decision output reports that the requested targets are not achievable under
the tested candidates. The rule does not optimize GMAC, storage, latency, or
integration effort in the same objective.

For a 64 by 64 patch and 16-bit output, the PU estimate follows the analytical
formula used by the project script,
`(width × height / 512²) × (input bands / 3)`. This produces 15.625 PU per
1,000 patches for RGB, 20.833 for four-band, and 67.708 for 13-band input.
These are formula-based estimates, not measured live API usage or a bill.
Model GMAC and uint16 input storage are reported separately. CPU timing comes
from a local microbenchmark and is not treated as generally representative
latency.

## 3. Results

### 3.1 Classification performance

| Split | Bands | Accuracy (%) | Across-seed SD (percentage points) | Macro-F1 (%) |
|---|---:|---:|---:|---:|
| Random | RGB | 98.56 | 0.09 | 98.50 |
| Random | 4-band | 99.11 | 0.04 | 99.06 |
| Random | 13-band | 99.28 | 0.05 | 99.26 |
| West-to-east | RGB | 94.72 | 0.00 | 94.50 |
| West-to-east | 4-band | 96.04 | 0.11 | 95.84 |
| West-to-east | 13-band | 96.78 | 0.29 | 96.54 |

The 13-band model has the highest mean accuracy and macro-F1 in both splits.
Its accuracy advantage over RGB is larger on the west-to-east split than on
the random split, but the west-to-east results remain substantially lower
overall. The SD column is across-seed variability only; it does not express
uncertainty over independent geographic regions.

![Mean accuracy by spectral-band configuration](figures/fig1_accuracy_by_bands.png)

### 3.2 Reliability constraints and adaptive routing

Under the all-class, 95% worst-seed recall target on the west-to-east split,
none of the tested configurations is feasible. Pasture is the limiting class;
the best recorded worst-seed recall for that class is 85.7%. This result
illustrates why average accuracy alone is insufficient for a reliability
constraint.

On the familiar/random evaluation, a confidence-routed RGB-to-four-band
configuration with a 5% routing rate achieves 99.12% mean accuracy at 23.5%
of the always-13-band estimated PU cost (15.885 versus 67.708 PU per 1,000
patches). This is one tested operating point, not evidence that the strategy
meets the same reliability target in a new region. The repository's decision
tables and routing outputs provide additional configurations and results.

![Per-class recall by band configuration](figures/fig2_per_class_recall.png)

### 3.3 Cost dimensions

The analytical data-cost estimate rises from 15.625 PU per 1,000 patches for
RGB to 20.833 for four bands and 67.708 for 13 bands. Separately, the model
estimates in the committed cost results are 1.814, 1.853, and 2.207 GMAC per
image, respectively; uint16 storage is 24,576, 32,768, and 106,496 bytes per
patch. The additional dimensions make different trade-offs visible, but are
not combined into a single optimized score. Integration effort has not been
quantified.

![Accuracy versus analytical data cost](figures/fig3_accuracy_vs_cost.png)

## 4. Discussion

The results support a conditional rather than universal interpretation of
additional spectral bands. In these experiments, the 13-band model has the
highest average classification scores, while RGB has the lowest analytical
processing-unit estimate. Adaptive routing offers an intermediate operating
point on the familiar split. However, the west-to-east class-wise recall
constraint rules out every tested candidate at the specified 95% threshold.
The right choice therefore depends on which reliability requirements are
non-negotiable and which cost dimensions have actually been measured.

The distinction between the proposed framework and the current implementation
is important. This study's executable recommendation rule applies recall and
optional accuracy gates and minimizes PU. It does not assign trade-off weights
to PU, GMAC, storage, and integration, nor does it quantify the latter. The
reported figures should not be presented as an experimentally validated
multi-cost optimization system.

Several limitations bound the evidence. The west-to-east split is constructed
within EuroSAT and remains an internal proxy for geographic shift. Performance
on it is not external geographic validation. The benchmark uses three seeds;
the standard deviations are descriptive across-seed variation, not
confidence intervals. PU is estimated analytically rather than measured from
live requests. GMAC and storage are estimates for these model configurations,
and local CPU timing should not be generalized to other hardware or deployment
conditions. No quantified integration-effort data are available.

## 5. Conclusions

Additional Sentinel-2 bands improve mean accuracy in this EuroSAT case study,
but their incremental value is conditional on the project's reliability
requirements and operational constraints. A reliability-first workflow
should rule out configurations that fail predeclared performance or
robustness targets, then compare feasible candidates across measured cost
dimensions. Any single-score recommendation requires declared weights and
sensitivity analysis.

The repository demonstrates only a narrower version of this workflow:
class-wise recall and optional accuracy constraints followed by minimization
of analytical PU. Under the current all-class west-to-east 95% worst-seed
recall target, no tested model qualifies. Further work should test independent
geographic data, measure live data-access costs and integration effort, and
evaluate whether recommendations remain stable as additional cost dimensions
and declared weights are introduced.

## Acknowledgments

No acknowledgments are included in this draft.

## References

Drusch, M., Del Bello, U., Carlier, S., Colin, O., Fernandez, V., Gascon, F.,
Hoersch, B., Isola, C., Laberinti, P., Martimort, P., Meygret, A., Spoto, F.,
Sy, O., Marchese, F., & Bargellini, P. (2012). Sentinel-2: ESA's Optical
High-Resolution Mission for GMES Operational Services. *Remote Sensing of
Environment, 120*, 25–36. https://doi.org/10.1016/j.rse.2011.11.026

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image
recognition. In *Proceedings of the IEEE Conference on Computer Vision and
Pattern Recognition* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90

Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A novel
dataset and deep learning benchmark for land use and land cover classification.
*IEEE Journal of Selected Topics in Applied Earth Observations and Remote
Sensing, 12*(7), 2217–2226. https://doi.org/10.1109/JSTARS.2019.2918242

Dream-Shield-Duo. (n.d.). *Dream-Shield-Duo repository*. GitHub.
https://github.com/airam-18/Dream-Shield-Duo
