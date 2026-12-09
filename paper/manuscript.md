# When Are Additional Sentinel-2 Bands Worth Their Cost?

*A Reliability-First Decision Framework and EuroSAT Case Study*

**Herlea Alexia-Ioana and Mociar Maria**

## Abstract

Multispectral satellite imagery offers additional spectral information, but
acquiring and processing more bands can increase operational costs. This paper
frames spectral-band selection as a reliability-first decision: first require
that a configuration meets project-defined performance and robustness
constraints; then compare feasible configurations across measured cost
dimensions. If a single recommendation is necessary, any scalar trade-off
should use declared weights and sensitivity analysis. We distinguish this
general framework from the narrower decision rule currently implemented in
the
Dream-Shield-Duo repository.

As an empirical case study, we compare RGB, four-band, and 13-band ResNet-18
classifiers on the 27,000-patch EuroSAT dataset. Across three seeds, 13 bands
achieve the highest mean accuracy on both the stratified random split and an
internal west-to-east split, while a confidence-routed RGB-to-four-band
configuration reaches 99.12% mean accuracy on the random split at an estimated
23.5% of the always-13-band analytical processing-unit cost.
Most of the gain comes from the near-infrared band: the 13-band model is
not significantly more accurate than the four-band model on the random
split. Routing 5% of patches by RGB confidence to the 13-band model matches
the always-13-band accuracy (99.28%) at 26.9% of its estimated cost. On the
west-to-east split, a learned routing rule outperforms confidence routing,
but only when it is fitted on data near the test region. The west-to-east
split remains difficult: no tested configuration satisfies a 95% worst-seed
recall constraint for every class, with Pasture the limiting class and a best
recorded worst-seed recall of 85.7%. Processing-unit figures are analytical
estimates rather than live bills; compute and storage are reported separately,
and integration effort is not quantified. The results illustrate why
reliability constraints and the evaluation setting matter, but do not validate
a general multi-cost weighting system or establish external geographic
generalization. Fixed routing budgets are imposed by test-set score ranking,
not a deployment-calibrated threshold.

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
| Routing rate r | Fraction of inputs routed to the multispectral second stage |
| Class set K | Set of land-cover classes evaluated |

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
that dissimilar costs can be collapsed into one number. If one option must be
selected, the decision-maker declares the weights used to combine costs and
checks whether the recommendation is sensitive to those weights.

The empirical repository implementation is narrower than this proposal. Its
current decision path filters candidate configurations by class-wise recall
and, optionally, accuracy, then minimizes analytical Sentinel Hub processing
units. It reports GMAC and storage separately; integration effort is not
measured. The implementation therefore does not constitute a validated,
weighted optimizer over all costs.

## 2. Related work

EuroSAT introduced 27,000 labeled Sentinel-2 patches and established a
benchmark for land-use and land-cover classification (Helber et al., 2019).
Large-scale self-supervised pretraining provides multispectral backbones that
can be fine-tuned for downstream remote-sensing tasks (Wang et al., 2023).
Residual networks remain a common and effective image-classification backbone
(He et al., 2016).

Model cascades and learned deferral use a cheap first stage and route difficult
or potentially incorrect cases to a stronger stage (Jitkrittum et al., 2023).
Kag et al. (2023) similarly learn when an edge system should query a more
expensive model. In the Dream-Shield-Duo setting, the stages observe different
spectral information rather than the same input through different models:
RGB is always available first, while the second stage receives the additional
bands requested at routing time.

## 3. Methods and assessment

### 3.1 Problem formulation

Let \(e\) index an evaluation split, \(s\in\mathcal{S}\) a training seed,
\(c\in\mathcal{C}\) a fixed-band or routed configuration, and
\(\mathcal{D}_{e,s}=\{(x_i,y_i)\}_{i=1}^{N_{e,s}}\) its test set. For prediction
\(\hat y_{i,e,s,c}\), accuracy and class-\(k\) recall are
\[
A_{e,s,c}=\frac{1}{N_{e,s}}\sum_{i=1}^{N_{e,s}}
\mathbf{1}[\hat y_{i,e,s,c}=y_i],
\]
and
\[
N_{e,s,k}=\sum_i\mathbf{1}[y_i=k],
\qquad
TP_{e,s,c,k}=\sum_i\mathbf{1}[y_i=k\wedge\hat y_{i,e,s,c}=k],
\qquad
R_{e,s,c,k}=\frac{TP_{e,s,c,k}}{N_{e,s,k}}.
\]
The reported mean accuracy and conservative per-class recall are
\[
\bar{A}_{e,c}=\frac{1}{|\mathcal{S}|}\sum_{s\in\mathcal{S}}A_{e,s,c},
\qquad
\underline{A}_{e,c}=\min_{s\in\mathcal{S}}A_{e,s,c},
\qquad
\underline{R}_{e,c,k}=\min_{s\in\mathcal{S}}R_{e,s,c,k}.
\]
Across-seed accuracy standard deviation, as reported in the results, is
\[
\mathrm{SD}_{e,c}=
\sqrt{\frac{1}{|\mathcal{S}|-1}\sum_{s\in\mathcal{S}}
(A_{e,s,c}-\bar A_{e,c})^2}.
\]
The minima and standard deviation describe the three observed seeds; they are
not confidence bounds on future performance.

Let \(x_R\) denote RGB and \(x_{\Delta,b}\) the \(b-3\) additional bands for a
four- or 13-band second stage. The routing score \(q(x_R)\) orders test
examples for fixed-budget analysis. For a test set of size \(N_{e,s}\), the
requested number of routed patches is
\[
m_r=\operatorname{round}(rN_{e,s}).
\]
Let \(I_r\) be the indices of the \(m_r\) highest routing scores:
\[
I_r=\operatorname{Top}_{m_r}\{q(x_{R,i})\}_{i=1}^{N_{e,s}}.
\]
The routing indicator and two-stage prediction are
\[
d_{r,i}=\mathbf{1}[i\in I_r],
\qquad
\sum_{i=1}^{N_{e,s}}d_{r,i}=m_r.
\]
For a routed patch,
\[
h_{r,b}(x_R,x_{\Delta,b})=f_b(x_R,x_{\Delta,b}).
\]
For a patch not routed to additional bands,
\[
h_{r,b}(x_R,x_{\Delta,b})=f_R(x_R).
\]
Thus, the reported curves use the test-set score distribution to impose the
requested budget; this is not a fixed-threshold deployment procedure. A
deployment threshold should be set on validation data, after which the
realized routing fraction may differ under distribution shift.

### 3.2 Dataset and evaluation splits

The case study uses the 27,000 EuroSAT all-band image patches, each represented
as a 64 by 64 pixel patch and assigned to one of ten classes. We evaluate two
fixed 70/15/15 train/validation/test partitions. Each configuration is trained
three times (seeds 42, 43 and 44) on the same fixed partitions:

1. **Random split:** a stratified random partition.
2. **West-to-east split:** within each class, samples are ordered by longitude;
   the western 70% is used for training, the next 15% for validation, and the
   eastern 15% for testing.

The second split is an internal EuroSAT proxy for geographic shift. It is not
an independent external-region test set and cannot establish generalization to
new locations.

### 3.3 Models and band configurations

We compare ResNet-18 classifiers initialized with the `SENTINEL2_ALL_MOCO`
weights from TorchGeo (Stewart et al., 2025), which were pretrained on
SSL4EO-S12 (Wang et al., 2023). The three inputs are B04/B03/B02 (RGB), those
three bands plus B08 (four-band), and all 13 bands. The benchmark notebook
records a common training and evaluation recipe across configurations. Its
64 by 64 patches are resized to the 224 by 224 model input.

Accuracy and macro-F1 are summarized over the three seeds. The reported
standard deviations describe variation across these seeds; they are not
confidence intervals. For class \(k\), precision \(P_k\), recall \(R_k\), and
class F1 are combined as
\[
F_{1,k}=\frac{2P_kR_k}{P_k+R_k},
\]
and the macro average is
\[
\mathrm{Macro\text{-}F1}=\frac{1}{|\mathcal{K}|}
\sum_{k\in\mathcal{K}}F_{1,k}.
\]
Macro-F1 gives each of the ten classes equal weight, irrespective of its
support in the test split.

### 3.4 General decision framework

For class-recall targets \(\boldsymbol{\tau}=(\tau_k)_{k\in\mathcal{K}}\)
and an optional worst-seed accuracy target \(\alpha\), define
\[
\mathcal{F}_e(\boldsymbol{\tau})=
\left\{c\in\mathcal{C}:
\underline{R}_{e,c,k}\geq\tau_k\ \forall k\in\mathcal{K}\right\}.
\]
When an accuracy floor is specified, the feasible set is
\[
\mathcal{F}_e(\boldsymbol{\tau},\alpha)=
\left\{c\in\mathcal{F}_e(\boldsymbol{\tau}):
\underline{A}_{e,c}\geq\alpha\right\}.
\]
The current repository rule (Dream-Shield-Duo, n.d.) selects the
lowest-data-cost feasible candidate, breaking exact cost ties by higher
worst-seed accuracy:
\[
c_e^\star=\operatorname{argmin}_{c\in\mathcal{F}_e}
\left(C_{\mathrm{PU}}(c),-\underline{A}_{e,c}\right).
\]
If \(\mathcal{F}_e\) is empty, the result is infeasible at the requested
targets; the implementation reports the best observed recall by class rather
than relaxing the constraints. In the committed decision table, feasibility
is evaluated using worst-seed test-set metrics. These results therefore
describe the tested EuroSAT splits; selecting a deployment system requires
predeclared targets and selection on validation data, followed by untouched
test or external-region evaluation.

The broader framework retains candidates on a Pareto frontier of measured
costs. Candidate \(c_1\) dominates \(c_2\) if it is no worse on every cost
dimension and strictly better on at least one. If one scalar ranking is
necessary, first normalize each measured cost \(C_j\) against an explicit
reference \(C_j^{\mathrm{ref}}\), then declare nonnegative weights:
\[
J_{\boldsymbol{w}}(c)=\sum_{j=1}^{m}w_j
\frac{C_j(c)}{C_j^{\mathrm{ref}}},
\qquad w_j\geq0,\quad\sum_{j=1}^{m}w_j=1.
\]
Weights and reference values are decision inputs, not learned experimental
results; sensitivity analysis should report whether the selected candidate
changes. Unmeasured costs remain unknown. This weighted multi-cost formulation
is proposed, not implemented or validated by the repository.

### 3.5 Routing rules and repository decision rule

The routing comparison includes RGB confidence, a class-prior rule, and
learned deferral. Confidence routing sends inputs with the lowest maximum
softmax probability to the second stage. A learned Diff-01 rule predicts
whether the second-stage prediction is likely to be correct while the RGB
prediction is incorrect, using held-out RGB-output features. The routing
target depends on the second-stage bands and cannot be known from RGB alone
at test time.

The repository assessment evaluates routing rates of 5%, 10%, 20%, and 30%.
On the familiar/random split, confidence and learned routing are compared
against the three-seed RGB, 4-band, and 13-band baselines. On the
west-to-east split, robustness is assessed by refitting the learned rule on
validation subsets representing the full, western, eastern, or random halves
of validation patches.

### 3.6 Cost accounting

For patch width \(W\), height \(H\), and \(b\) requested bands, the analytical
16-bit Sentinel Hub processing-unit estimate used by the project is
\[
P(b;W,H)=\frac{WH}{512^2}\frac{b}{3}.
\]
For an RGB-first pipeline, RGB is requested for every patch and only the
additional \(b-3\) bands are requested for routed patches. Its expected
data cost per patch is therefore
\[
C_{\mathrm{PU}}(r,b)=P(3;W,H)+rP(b-3;W,H).
\]
Its ratio to an always-13-band request is
\[
\rho_{\mathrm{PU}}(r,b)=
\frac{C_{\mathrm{PU}}(r,b)}{P(13;W,H)}
=\frac{3+r(b-3)}{13}.
\]
For \(64\times64\) patches, this gives 15.625 PU per 1,000 RGB patches,
20.833 for four bands, and 67.708 for 13 bands. At \(r=0.05\), routing to
four bands has \(\rho_{\mathrm{PU}}=3.05/13\approx23.5\%\); at \(r=0.20\),
routing to 13 bands has \(\rho_{\mathrm{PU}}=5/13\approx38.5\%\). These are
formula-based estimates, not live API usage or a bill.

The same additive accounting applied to model operations gives
\[
C_{\mathrm{GMAC}}(r,b)=G_3+rG_b,
\]
where \(G_3\) and \(G_b\) are the measured per-image operations of the RGB and
second-stage classifiers. This assumes both model stages run on routed samples
and is an expected-work estimate, not a latency guarantee. Input storage is
similarly accounted as RGB storage plus \(r\) times the storage of the added
bands. GMAC, storage, and local CPU timings are reported separately; the
repository does not combine them with PU or quantify integration effort.

## 4. Results

### 4.1 Classification performance

| Split / bands | Accuracy (%) | SD (pp) | Macro-F1 (%) |
|---|---:|---:|---:|
| Random / RGB | 98.56 | 0.09 | 98.50 |
| Random / 4-band | 99.11 | 0.04 | 99.06 |
| Random / 13-band | 99.28 | 0.05 | 99.26 |
| West-to-east / RGB | 94.72 | 0.00 | 94.50 |
| West-to-east / 4-band | 96.04 | 0.11 | 95.84 |
| West-to-east / 13-band | 96.78 | 0.29 | 96.54 |

The 13-band model has the highest mean accuracy and macro-F1 in both splits.
Its accuracy advantage over RGB is larger on the west-to-east split than on
the random split, but the west-to-east results remain substantially lower
overall. The SD column is across-seed variability only; it does not express
uncertainty over independent geographic regions.

McNemar tests on the paired test-set predictions show that both the 4-band
and 13-band models are significantly more accurate than RGB in every seed on
both splits (p < 0.05). The 13-band versus 4-band difference, however, is not
significant in any seed on the random split (largest p = 0.38) and is
significant in two of three seeds on the west-to-east split. Most of the
benefit of the additional bands is therefore already captured by adding the
near-infrared band. The per-seed tests are in
`paper/tables/table2_mcnemar.csv`.

![Mean accuracy by spectral-band configuration and split](figures/fig1_accuracy_by_bands.png)

### 4.2 Reliability constraints and adaptive routing

Under the all-class, 95% worst-seed recall target on the west-to-east split,
none of the tested configurations is feasible. Pasture is the limiting class;
the best recorded worst-seed recall for that class is 85.7%. This result
illustrates why average accuracy alone is insufficient for a reliability
constraint.

On the familiar/random evaluation, a confidence-routed RGB-to-four-band
configuration with a 5% routing rate achieves 99.12% mean accuracy at 23.5%
of the always-13-band estimated PU cost (15.885 versus 67.708 PU per 1,000
patches). Routing the same 5% of patches to the 13-band model instead
gives 99.28% mean accuracy, equal to always using all 13 bands, at 26.9% of
the always-13-band PU cost. On this split, the learned rules never
significantly outperform confidence routing: paired bootstrap differences
between learned and confidence routing lie between -0.07 and +0.03
percentage points. These are tested operating points, not evidence that the
strategy meets the same reliability target in a new region. The repository's decision
tables and routing outputs provide additional configurations and results.

The paired test-set comparisons quantify when the additional bands are useful.
Across the three training seeds, 13-band configurations improve mean accuracy
by 0.72 percentage points over RGB on the random split and by 2.07 percentage
points over RGB on the west-to-east split. Relative to 4-band inputs, the gains
are smaller: 0.17 percentage points on the random split and 0.74 percentage
points on the west-to-east split. The smallest and largest seed gains are
reported by `scripts/analyze_band_decisions.py` and are committed in
`paper/tables/table7_pairwise_band_gains.csv`.

The operating-point recommendation is therefore conditional. At 95% and 97%
worst-seed recall over all ten classes, the familiar random-split result
routes 5% or 10% of patches from RGB to a 4-band second stage. At a 99%
target, no tested configuration is feasible. On the west-to-east split, no
95%, 97%, or 99% all-class target is feasible; Pasture remains the limiting
class. These exact recommendations are reproduced in
`paper/tables/table8_operating_recommendations.csv`.

![Per-class recall by band configuration and split](figures/fig2_per_class_recall.png)

Additional routing results are available in
[`results/routing/routing_summary.csv`](../results/routing/routing_summary.csv)
and the robustness split summaries in
[`results/robustness/routing_val_subsets_summary.csv`](../results/robustness/routing_val_subsets_summary.csv).
These files contain the exact values for confidence, learned Diff-01, learned
Diff-Prob, class-prior, random, and oracle routing operating points.

| Split / pipeline | Rate (%) | Accuracy (%) | PU (%) |
|---|---:|---:|---:|
| Random / RGB-only | 0 | 98.56 | 23.1 |
| Random / 4-band confidence | 5 | 99.12 | 23.5 |
| Random / 4-band confidence | 10 | 99.12 | 23.8 |
| West-to-east / RGB-only | 0 | 94.72 | 23.1 |
| West-to-east / 4-band learned | 5 | 95.74 | 23.5 |
| West-to-east / 13-band learned | 10 | 96.81 | 30.8 |
| West-to-east / 13-band learned | 20 | 97.17 | 38.5 |

The familiar 5% confidence-routed four-band result does not outperform every
other random-split configuration, but it provides a concrete low-cost routing
example. In the west-to-east case, the learned Diff-01 rule significantly
outperforms confidence routing to 13 bands at every tested rate (+0.22 to
+0.36 percentage points, paired bootstrap 95% intervals excluding zero). A
learned route to 13 bands at 10% reaches approximately the 13-band baseline
accuracy at 30.8% of its analytical PU cost, while 20% routing reaches 97.17%
mean accuracy. The learned west-to-east rows use a rule fitted on the full
validation set, which includes patches close to the test region.

The robustness check shows that this advantage depends on where the rule's
fitting data come from. When Diff-01 is refitted only on the western half of
the validation patches, farthest from the test region, its advantage over
confidence routing to 13 bands is no longer significant at any rate (+0.00 to
+0.13 percentage points, all intervals including zero), and its AUROC for
identifying patches that gain from the extra bands falls to 0.890, below
confidence routing (0.920). Refitted on the eastern half, the advantage
remains significant at every rate (+0.22 to +0.36 percentage points). Rules
fitted on random halves of the same size, averaged over 20 draws, stay close
to the full rule (96.78% versus 96.81% at a 10% rate), so the drop is not
explained by the smaller fitting set alone. The 96.81% and 97.17% operating
points should therefore not be expected in a region with no fitting data near
it; there, confidence routing is the safer choice.

### 4.3 Cost dimensions

The analytical data-cost estimate rises from 15.625 PU per 1,000 patches for
RGB to 20.833 for four bands and 67.708 for 13 bands. Separately, the model
estimates in the committed cost results are 1.814, 1.853, and 2.207 GMAC per
image, respectively; uint16 storage is 24,576, 32,768, and 106,496 bytes per
patch. The additional dimensions make different trade-offs visible, but are
not combined into a single optimized score. Integration effort has not been
quantified.

![Accuracy versus analytical data cost](figures/fig3_accuracy_vs_cost.png)

## 5. Discussion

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

Near-infrared carries much of the gain in the tested EuroSAT configurations.
The 4-band model retains most of the 13-band improvement in both splits at a
lower analytical data cost. However, routing gains and class-wise gains are
not uniform, so bands should remain selectable rather than automatically
requested for every image.

Several limitations bound the evidence. The west-to-east split is constructed
within EuroSAT and remains an internal proxy for geographic shift. Performance
on it is not external geographic validation. The benchmark uses three seeds;
the standard deviations are descriptive across-seed variation, not
confidence intervals. The repository's feasibility table applies constraints
to worst-seed metrics measured on the benchmark test splits. This makes its
recommendation an in-sample, benchmark-specific diagnostic rather than an
unbiased estimate of deployment performance; operational selection should
use validation data and preserve an untouched test set. PU is estimated
analytically rather than measured from live requests. GMAC and storage are
estimates for these model configurations, and local CPU timing should not be
generalized to other hardware or deployment conditions. No quantified
integration-effort data are available.

## 6. Conclusions

Additional Sentinel-2 bands improve mean accuracy in this EuroSAT case study,
but their incremental value is conditional on the project's reliability
requirements and operational constraints. A reliability-first workflow
should rule out configurations that fail predeclared performance or
robustness targets, then compare feasible candidates across measured cost
dimensions. Any single-score recommendation requires declared weights and
sensitivity analysis.

Three findings stand out in the case study. First, most of the accuracy
gain from additional bands is already obtained by adding the near-infrared
band; the 13-band model is not significantly better than the four-band model
on the random split. Second, on familiar data, confidence routing that
requests extra bands for only 5% of patches matches the always-13-band
accuracy at about a quarter of its estimated data cost, and learned routing
rules do not improve on it. Third, under the west-to-east shift, a learned
routing rule helps only when it is fitted on data close to the target region;
without such data, confidence routing is the safer default.

The repository demonstrates only a narrower version of this workflow:
class-wise recall and optional accuracy constraints followed by minimization
of analytical PU. Under the current all-class west-to-east 95% worst-seed
recall target, no tested model qualifies. Further work should test independent
geographic data, measure live data-access costs and integration effort,
estimate how many labelled target-region patches a learned routing rule
needs, and evaluate whether recommendations remain stable as additional cost dimensions
and declared weights are introduced.

## 7. Limitations

The case study uses one nearly saturated EuroSAT benchmark with ten classes
and may not transfer to harder tasks or independent regions. The west-to-east
split conflates spatial, landscape, and seasonal variation. Routing differences
are consistent across seeds but small in absolute test-image counts. Routing
budgets are imposed by ranking test-set scores, not by a fixed validation-
calibrated threshold; the resulting curves are not deployment-calibrated.
PU values are analytical rather than measured live tariffs. The number of
target-region labels needed to stabilize a learned routing rule remains open.

The additional-spectral-band conclusion is currently validated for the
committed ResNet-18 architecture under a matched TorchGeo/SSL4EO-S12
fine-tuning recipe. It should not be generalized to EfficientNet, MobileNet,
or ResNet-50 until those runs are completed. The repository provides
`scripts/multimodel_benchmark.py` for that fair four-architecture,
three-band-set, two-split, three-seed protocol; it does not fabricate
multi-model results without prediction and log files.

## Data and code availability

The repository provides the notebook workflows, committed result CSVs,
figures, and recommendation scripts needed to inspect and reproduce the
reported summaries. The trained weights of all 18 models (three band sets,
two splits, three seeds) are publicly available on Hugging Face at
https://huggingface.co/alexiaherlea/eurosat-band-benchmark.

## Acknowledgments

No acknowledgments are included.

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
Sensing, 12(7), 2217–2226. https://doi.org/10.1109/JSTARS.2019.2918242

Dream-Shield-Duo. (2026). *Dream-Shield-Duo repository*. GitHub.
https://github.com/airam-18/Dream-Shield-Duo

Jitkrittum, W., Gupta, N., Menon, A. K., Narasimhan, H., Rawat, A. S., &
Kumar, S. (2023). When does confidence-based cascade deferral suffice? In
*Advances in Neural Information Processing Systems*.

Kag, A., Fedorov, I., Gangrade, A., Whatmough, P., & Saligrama, V. (2023).
Efficient edge inference by selective query. In *International Conference on
Learning Representations*.

Stewart, A. J., Robinson, C., Corley, I. A., Ortiz, A., Lavista Ferres, J. M.,
& Banerjee, A. (2025). TorchGeo: Deep learning with geospatial data. *ACM
Transactions on Spatial Algorithms and Systems, 11*(4), 1–28.

Wang, Y., Braham, N. A. A., Xiong, Z., Liu, C., Albrecht, C. M., & Zhu,
X. X. (2023). SSL4EO-S12: A large-scale multimodal, multitemporal dataset
for self-supervised learning in Earth observation. *IEEE Geoscience and
Remote Sensing Magazine, 11*(3), 98–106.
