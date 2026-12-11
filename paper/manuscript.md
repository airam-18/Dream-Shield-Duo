---
author:
- Maria Dalia Mociar
- Alexia-Ioana Herlea
title: Is RGB Confidence Enough? Deciding When Sentinel-2 Multispectral
  Bands Are Worth Requesting
---

***Abstract*—Multispectral satellite imagery improves land-cover
classification, but requesting every spectral band for every image
multiplies data volume and download cost. We ask whether the benefit of
additional bands can be anticipated from RGB alone, so that extra bands
are requested only where they help. On EuroSAT, we train RGB, four-band
and 13-band ResNet-18 classifiers under one identical protocol and
evaluate them on a random split and on a west–east split whose test
regions lie about 1,400 km from the training regions. Extra bands add
0.72 percentage points (pp) of accuracy in familiar regions and 2.06 pp
in unseen regions; most of the gain is obtained with a single
near-infrared band. Requesting 13 bands costs 4.3$\times$ the data of
RGB but only 1.22$\times$ the computation. A two-stage pipeline that
classifies every image from RGB and requests the missing bands for 5% of
images matches the 13-band classifier (99.28%) at 27% of its data cost.
In familiar regions, the RGB model’s confidence selects these images as
well as a learned deferral rule; in unseen regions, the learned rule is
significantly better (+0.22 to +0.36 pp) and with 20% routing exceeds
the 13-band classifier (97.17% vs. 96.78%) at 38% of the data cost. A
robustness analysis shows that this advantage requires fitting data near
the target region: refitted on the half of the validation data farthest
from it, the learned rule is no longer significantly better than
confidence. We convert these measurements into a decision rule that
returns the cheapest configuration meeting a project’s per-class
accuracy targets.**

***Index Terms*—Sentinel-2, multispectral imagery, land-cover
classification, model cascades, learned deferral, cost-aware inference,
spatial generalization.**

# Introduction

Sentinel-2 records 13 spectral bands \[1\], from visible light to
short-wave infrared. Bands outside the visible range carry information
about vegetation, moisture and built materials that RGB images do not,
and deep classifiers trained on all bands generally outperform RGB-only
models on land-cover benchmarks \[2, 3\]. The additional bands are not
free: a 13-band request contains 4.3$\times$ the pixel values of an RGB
request, and commercial and public processing services bill in
proportion to the number of requested bands \[4\]. For large mapping
projects, this cost is paid for every image, whether the extra bands
change the prediction or not.

Most images, however, are classified correctly from RGB alone. If the
images that need extra bands could be identified in advance, a pipeline
could classify everything from RGB and request the remaining bands only
for that subset. This is a cascade with deferral \[5, 6\]: a cheap first
stage handles most inputs and defers the rest to an expensive second
stage. Two features distinguish our setting from the standard one.
First, the second stage does not merely use a larger model; it observes
physically different information that the first stage never sees.
Second, practical mapping is applied to regions outside the training
data, where the first stage’s confidence may be a poor guide.

We study these questions on EuroSAT \[2\] and make four contributions:

- A controlled comparison of RGB, four-band and 13-band classifiers
  trained with one identical protocol from the same Sentinel-2
  pretrained weights, evaluated on a random split and on a spatially
  separated west–east split.

- A cost analysis separating data cost, storage and computation, showing
  that the cost of additional bands lies almost entirely in data.

- An evaluation of routing rules for RGB-first pipelines—random,
  confidence-based, class-prior and learned deferral \[5\]—across
  routing budgets and both splits, with paired significance tests, and a
  robustness analysis showing that the benefit of learned deferral under
  spatial shift depends on fitting data from near the target region.

- A decision rule, released as code, that returns the cheapest
  configuration meeting user-specified per-class accuracy targets.

# Related Work

## Multispectral versus RGB classification

EuroSAT introduced 27,000 labelled Sentinel-2 patches with all 13 bands
\[2\]; its single-band analysis found the visible bands individually
most informative. Self-supervised pretraining on large Sentinel-2
archives, such as SSL4EO-S12 \[3\], provides multispectral backbones
that reach high accuracy after fine-tuning. Knowledge distillation
transfers multispectral knowledge to RGB students \[7\], removing the
need for extra bands at inference, but applies one fixed input
configuration to every image.

## Cascades, deferral and routing

Selective classification abstains on uncertain inputs \[8\]. Model
cascades defer uncertain inputs to a stronger model. Jitkrittum et al.
\[5\] showed that deferring on low confidence is often near-optimal, and
identified settings—specialist second models, label noise and
distribution shift—where learned post-hoc deferral rules perform better.
Kag et al. \[6\] learned an edge router that queries a cloud model only
when it is expected to help, motivated by communication cost. In both,
the two stages observe the same input.

## Cost-aware acquisition

Active feature acquisition decides per instance which features to
acquire under a cost \[9, 10\]. In remote sensing, Uzkent and Ermon
\[11\] used low-resolution imagery to decide where to acquire costly
high-resolution imagery, and adaptive multimodal methods select input
modalities per sample \[12\]. On-board systems filter observations
before downlink to save bandwidth \[13\]. We study the spectral analogue
of these acquisition decisions.

## Spatial evaluation

Random splits of spatially autocorrelated imagery overestimate accuracy
compared with spatially blocked splits \[14\]. Benchmarks such as reBEN
\[15\] therefore assign splits by geography. We evaluate every
configuration on both a random and a spatially separated split.

# Problem Formulation

Let $x_R$ be the RGB channels of an image and $x_M$ its multispectral
channels, with label $y$. A first-stage classifier $f_R(x_R)$ uses
$b_1 = 3$ bands; a second-stage classifier $f_M(x_M)$ uses
$b_2 \in \{4, 13\}$ bands. A routing rule assigns each image a score
$s(x_R)$ computed from RGB outputs only. For a routing rate
$r \in [0,1]$, the fraction $r$ of images with the highest scores is
sent to $f_M$, for which the $b_2 - b_1$ missing bands are requested.
With a per-band data cost, the expected data cost relative to always
requesting 13 bands is $$C(r) = \frac{b_1 + r\,(b_2 - b_1)}{13}.
\label{eq:cost}$$ The optimal rule routes an image when the expected
gain in correctness exceeds a threshold $\tau$ \[5\]:
$$\mathbb{1}\!\left[\,P(f_M \text{ correct} \mid x_R) - P(f_R \text{ correct} \mid x_R) > \tau\,\right].
\label{eq:optimal}$$ The second term is estimated by the RGB model’s
calibrated confidence. The first term must be learned. We use the
sample-level benefit
$$\Delta(x) = \mathbb{1}[f_M(x_M) = y] - \mathbb{1}[f_R(x_R) = y]
\label{eq:delta}$$ as a training target (*Diff-01* in \[5\]). Because
$\Delta$ depends on $x_M$ and $y$, it is a label for fitting the rule on
held-out data, never an input at test time.

<figure id="fig:pipeline">
<img src="figures/fig1_pipeline.png" />
<figcaption>RGB-first pipeline. Every image is classified from RGB; a
fraction <span class="math inline"><em>r</em></span>, selected from RGB
outputs only, is reclassified after requesting the missing
bands.</figcaption>
</figure>

# Experimental Setup

## Data

We use the EuroSAT all-bands release \[2\]: 27,000 Sentinel-2 Level-1C
patches of $64 \times 64$ pixels at 10 m, labelled with 10 land-cover
classes. The GeoTIFF files store band B8A last; we reorder bands to the
order expected by the pretrained weights (B01–B08, B8A, B09–B12). RGB
(B04, B03, B02) and four-band (RGB + B08) inputs are cut from the same
files, so all configurations see identical patches.

## Splits

The *random* split is stratified 70/15/15 (seed 42). The *west–east*
split sorts each class by patch longitude and assigns the western 70% to
training, the next 15% to validation and the eastern 15% to testing;
class proportions are therefore identical across splits. Training
patches have a mean longitude of 4.1$^\circ$E and test patches
24.4$^\circ$E, about 1,400 km apart.

## Models and training

All classifiers are ResNet-18 networks \[16\] initialized from the
SSL4EO-S12 MoCo weights for 13-band Sentinel-2 data distributed with
TorchGeo \[3, 17\]. For $k < 13$ bands, we keep the first-layer filters
of the selected bands, scaled by $13/k$. All layers are fine-tuned for
10 epochs with AdamW \[18\] (learning rate $10^{-4}$, weight decay
$10^{-4}$), a cosine schedule, batch size 64, label smoothing 0.1
\[19\], random flips and 90$^\circ$ rotations, and mixed precision.
Reflectances are divided by 10,000 and patches resized to
$224 \times 224$ pixels. The epoch with the highest validation accuracy
is kept. Each of the 3 band sets $\times$ 2 splits is trained with seeds
42, 43 and 44 (18 models) on an NVIDIA T4 GPU.

## Routing rules

We compare: *random* routing (mean of 200 permutations); *confidence*,
routing the lowest maximum softmax probabilities (margin and entropy
behaved similarly); *class prior*, routing RGB-predicted classes in
order of their validation error rate; *learned (Diff-01)*, a
class-balanced logistic regression predicting $\Delta = 1$ from 32
RGB-output features (sorted and raw probabilities, entropy, margin,
one-hot predicted class); *learned (Diff-Prob)*, a gradient-boosted
regression of $p_M(y) - p_R(y)$ on the same features; and an *oracle*
that routes images with $\Delta = 1$ first. All rules are fitted on the
validation split and evaluated on the test split, at
$r \in \{0.05, 0.10, 0.20, 0.30\}$, for second stages with 4 and 13
bands.

*Robustness.* On the west–east split, validation patches lie between the
training and test regions. To test whether the learned rule depends on
this, we refit Diff-01 on three subsets of the validation split, each
taken within every class: the western half (farthest from the test
region), the eastern half (closest to it), and a random half (20 draws),
which controls for the smaller fitting set.

## Costs and statistics

Data cost follows the Copernicus Sentinel Hub processing-unit
definition, proportional to the number of requested bands \[4\], giving
Eq. (1). Computation is counted as multiply–accumulate operations
(MACs); latency is measured on a laptop CPU (Intel Core, 12th
generation) over three rounds in rotated order. Band sets are compared
with exact McNemar tests \[20\] on paired test predictions, per seed.
Routing rules are compared with confidence routing by paired bootstrap
(2,000 resamples of test images, averaged over seeds) \[21\].

# Results

## Effect of additional bands

<div id="tab:accuracy">

| Split     | Bands   |       Accuracy       | Macro F1  | Errors |
|:----------|:--------|:--------------------:|:---------:|:------:|
| Random    | RGB     |   98.56 $\pm$ 0.09   |   98.50   |   58   |
|           | 4-band  |   99.11 $\pm$ 0.04   |   99.06   |   36   |
|           | 13-band | **99.28** $\pm$ 0.05 | **99.26** |   29   |
| West–east | RGB     |   94.72 $\pm$ 0.00   |   94.50   |  214   |
|           | 4-band  |   96.04 $\pm$ 0.11   |   95.84   |  160   |
|           | 13-band | **96.78** $\pm$ 0.29 | **96.54** |  130   |

Test accuracy and macro F1 (%), mean $\pm$ SD over three seeds

</div>

Errors: mean number of misclassified test images (of 4,050).

Table I reports accuracy for each band set. On the random split, 13
bands add 0.72 pp over RGB; on the west–east split, they add 2.06 pp.
All configurations lose accuracy on unseen regions, RGB the most
($-3.84$ pp against $-2.50$ pp for 13 bands). Both 13-band and four-band
models differ significantly from RGB in every seed and on both splits
(McNemar, $p < 0.02$; Table II). The difference between 13 and four
bands is not significant on the random split in any seed. A single
near-infrared band thus provides 76% of the 13-band gain on the random
split and 64% on the west–east split.

<div id="tab:mcnemar">

| Split     | Comparison (A vs. B) | Only A | Only B | Seeds $p<0.05$ |
|:----------|:---------------------|:------:|:------:|:--------------:|
| Random    | 13-band vs. RGB      |  41.7  |  12.3  |      3/3       |
|           | 4-band vs. RGB       |  35.7  |  13.3  |      3/3       |
|           | 13-band vs. 4-band   |  19.3  |  12.3  |      0/3       |
| West–east | 13-band vs. RGB      | 136.7  |  53.0  |      3/3       |
|           | 4-band vs. RGB       | 117.3  |  63.7  |      3/3       |
|           | 13-band vs. 4-band   |  85.3  |  55.3  |      2/3       |

Paired comparison of band sets on the test split

</div>

Only A/B: mean number of test images classified correctly by one model
and not the other. Exact McNemar test per seed.

<div class="figure*">

<img src="figures/fig2_per_class_recall.png" style="width:92.0%"
alt="image" />

</div>

Gains concentrate in vegetation and water classes (Fig. 2). On the
west–east split, PermanentCrop recall rises from 82.4% (RGB) to 95.8%
(four bands), AnnualCrop from 95.6% to 98.7% and River from 95.1% to
97.9% (13 bands). Pasture stays between 80.8% and 81.7% for every band
set: its errors under regional shift are not resolved by spectral
information. Additional bands are not uniformly beneficial: four-band
HerbaceousVegetation recall on the west–east split (90.6%) is lower than
RGB (93.0%), while 13 bands reach 96.1%.

The two models also make partly different errors. On the west–east
split, an average of 53 test images are classified correctly by RGB and
incorrectly by the 13-band model, against 137 in the opposite direction;
on the random split, 12 against 42.

## Costs

<div id="tab:cost">

|                             |  RGB  | 4-band | 13-band |
|:----------------------------|:-----:|:------:|:-------:|
| Bands requested             |   3   |   4    |   13    |
| Data (PU per 1,000 patches) | 15.6  |  20.8  |  67.7   |
| Storage per patch (KB)      | 24.6  |  32.8  |  106.5  |
| Computation (GMACs)         | 1.81  |  1.85  |  2.21   |
| Parameters (M)              | 11.18 | 11.19  |  11.21  |
| CPU latency (ms/image)      | 22.7  |  23.5  |  22.4   |

Cost per configuration

</div>

PU: Copernicus Sentinel Hub processing units for $64\times64$-pixel
outputs. Latency: median, batch 64, three rotated rounds; per-round
ranges overlapped (17–36 ms).

Table III separates the costs. Data and storage scale with the number of
bands: 13 bands cost 4.3$\times$ RGB. Computation grows by only
1.22$\times$, because only the first convolution depends on the number
of input bands, and CPU latency differences were smaller than run-to-run
variability. The case for requesting fewer bands therefore rests on data
cost, not on computation. Because the RGB model always runs, an
RGB-first pipeline with a 13-band second stage saves computation only
for $r < 18\%$, whereas its data cost, Eq. (1), stays below that of a
13-band request for every $r < 1$.

## Routing

<div class="table*">

|                                     | Random split |           |           |           | West–east split |               |               |               |
|:------------------------------------|:------------:|:---------:|:---------:|:---------:|:---------------:|:-------------:|:-------------:|:-------------:|
| 2-5(lr)6-9 Routing rate $r$         |      0%      |    5%     |    10%    |    20%    |       0%        |      5%       |      10%      |      20%      |
| Data cost vs. 13 bands              |     23%      |    27%    |    31%    |    38%    |       23%       |      27%      |      31%      |      38%      |
| Random                              |    98.56     |   98.60   |   98.63   |   98.70   |      94.72      |     94.82     |     94.92     |     95.13     |
| Class prior                         |    98.56     | 98.61$^-$ | 98.66$^-$ | 98.66$^-$ |      94.72      |   95.37$^-$   |   95.43$^-$   |   96.31$^-$   |
| Confidence                          |    98.56     | **99.28** | **99.28** | **99.28** |      94.72      |     95.84     |     96.44     |     96.89     |
| Learned (Diff-Prob)                 |    98.56     |   99.20   |   99.26   | **99.28** |      94.72      |     95.97     |     96.62     |     96.86     |
| Learned (Diff-01)                   |    98.56     |   99.21   |   99.23   |   99.25   |      94.72      | **96.07**$^+$ | **96.81**$^+$ | **97.17**$^+$ |
| Oracle (upper bound)                |    98.56     |   99.59   |   99.59   |   99.59   |      94.72      |     98.09     |     98.09     |     98.09     |
| 13-band only ($r=100\%$, cost 100%) |    99.28     |           |           |           |      96.78      |               |               |               |

$^+$/$^-$: significantly better/worse than confidence routing (paired
bootstrap 95% CI excludes zero). Unmarked differences from confidence
are not significant.

</div>

<div class="figure*">

<img src="figures/fig3_accuracy_vs_cost.png" style="width:92.0%"
alt="image" />

</div>

Table IV and Fig. 3 show the routing results. On the random split,
routing the 5% least confident images matches the 13-band classifier
(99.28%) at 27% of its data cost. Neither learned rule improves on
confidence: all differences are within $\pm 0.08$ pp, and the only
significant one (Diff-01 with a four-band second stage at 20%) favours
confidence. Confidence also ranks the images that benefit slightly
better: its AUROC for predicting $\Delta = 1$ is 0.971, against 0.952
for the learned rule.

On the west–east split, confidence-based routing is less effective
(AUROC 0.920), and the Diff-01 rule is significantly better at every
budget: +0.22 pp at 5%, +0.36 pp at 10% and +0.28 pp at 20% (95% CIs
\[0.05, 0.41\], \[0.18, 0.55\] and \[0.12, 0.45\]). The same holds with
a four-band second stage at 5%, 10% and 30%. The Diff-Prob rule is not
significantly different from confidence at any budget on either split.
At 10% routing, the Diff-01 pipeline already matches the 13-band
classifier (96.81% vs. 96.78%) at 31% of the data cost; at 20% it
exceeds it (97.17%) at 38%. Class-prior routing is significantly worse
than confidence on both splits. The oracle shows that substantial
headroom remains (99.59% and 98.09%).

## Robustness of learned routing

<div id="tab:robust">

| Rule (fitting set)    |     Lon.      |    5%     |    10%    |    20%    | AUROC |
|:----------------------|:-------------:|:---------:|:---------:|:---------:|:-----:|
| Confidence            |       –       |   95.84   |   96.44   |   96.89   | 0.920 |
| Learned (full)        | 16.3$^\circ$E | 96.07$^+$ | 96.81$^+$ | 97.17$^+$ | 0.927 |
| Learned (west half)   | 14.9$^\circ$E |   95.97   |   96.57   |   96.89   | 0.890 |
| Learned (random half) | 16.3$^\circ$E |   96.06   |   96.78   |   97.09   | 0.917 |
| Learned (east half)   | 17.7$^\circ$E | 96.16$^+$ | 96.81$^+$ | 97.12$^+$ | 0.930 |

West–east test accuracy (%) of RGB-first pipelines (13-band second
stage) with Diff-01 refitted on validation subsets

</div>

Lon.: mean longitude of the fitting set. $^+$: significantly better than
confidence (paired bootstrap 95% CI excludes zero); the random half,
averaged over 20 draws, was not tested. AUROC for predicting
$\Delta = 1$. Mean number of positive examples ($\Delta = 1$) in the
fitting set: 111 (full), 42 (west half), 69 (east half).

Table V shows that the learned rule’s advantage on the west–east split
depends on where its fitting data come from. Refitted on a random half
of the validation patches, it performs like the full rule, so the
smaller fitting set is not the cause. Refitted on the western half,
farthest from the test region, its gain over confidence shrinks to
+0.12, +0.12 and 0.00 pp at 5, 10 and 20% routing, and is not
significant at any budget (also +0.13 pp at 30%). Its ranking of routing
candidates falls below confidence (AUROC 0.890 vs. 0.920). Refitted on
the eastern half, closest to the test region, it is significantly better
than confidence at every budget (+0.22 to +0.36 pp). With a four-band
second stage the pattern is the same, except for a small significant
gain of the western-half rule at 5% routing (+0.21 pp).

## Decision rule

For each region type (random split as familiar, west–east as unseen), we
characterize 19 configurations—three single-stage band sets and 16
RGB-first pipelines (4- or 13-band second stage, confidence or Diff-01
routing, $r \in \{5, 10, 20, 30\}\%$)—by their data cost and per-class
recall in the worst of the three seeds. Given a set of classes and
recall targets, the rule returns the cheapest configuration meeting all
targets, or reports the best achievable recall for each class that falls
short. Table VI lists recommendations for typical projects.
Configurations that use learned routing in unseen regions assume a
fitting set from near the target region (Section V-D); without one,
confidence routing should be used.

<div id="tab:decision">

| Project classes | Target | Familiar region                | Unseen region                   |
|:----------------|:-------|:-------------------------------|:--------------------------------|
| Water, forest   | 97%    | RGB (23%)                      | 4-band (31%)                    |
| Urban           | 97%    | RGB (23%)                      | RGB$\to$<!-- -->13, L, 5% (27%) |
| Agriculture     | 95%    | RGB$\to$<!-- -->4, C, 5% (23%) | not achievable$^\ast$           |
| All classes     | 95%    | RGB$\to$<!-- -->4, C, 5% (23%) | not achievable$^\ast$           |

Cheapest configuration meeting a per-class recall target

</div>

Data cost relative to 13 bands in parentheses. RGB$\to$$b$: RGB-first
pipeline with a $b$-band second stage; C: confidence, L: learned
(Diff-01) routing. $^\ast$Pasture reaches at most 85.7% worst-seed
recall with any configuration.

# Discussion

*When confidence suffices.* In familiar regions, RGB confidence is close
to a sufficient statistic for the value of extra bands. The 13-band
classifier is uniformly accurate there, so the first term of Eq. (2) is
nearly constant and the optimal rule reduces to thresholding RGB
confidence. This matches the generalist setting of Jitkrittum et al.
\[5\]. In unseen regions, RGB confidence is miscalibrated and the
learned rule partly corrects for this, consistent with their observation
that post-hoc rules help under distribution shift. The robustness
analysis qualifies this: the correction is learned only from patches
that resemble the target region. Fitted on patches near the training
region, the rule ranks routing candidates worse than confidence (AUROC
0.890 vs. 0.920). In practice, a learned rule pays off only if a small
labelled set from the target area is available; otherwise confidence is
the safer default.

*Near-infrared carries most of the benefit.* Four-band models recover
most of the 13-band gain at less than a third of its data cost. Projects
that cannot afford 13 bands should request near-infrared before any
other band.

*More bands cannot fix every error.* Pasture errors in unseen regions
persist with every band set and are reduced only partially by the
oracle. Such errors call for training data from the target region rather
than additional spectral input. The decision rule makes this explicit by
reporting such targets as not achievable.

*Combining models exceeds either one.* Because RGB and multispectral
models make partly different errors, RGB-first pipelines can exceed the
multispectral model alone. The gap to the oracle suggests that better
routing scores could recover further accuracy.

# Limitations

Results are obtained on a single, nearly saturated dataset with 10
classes in Europe, and may not transfer to harder tasks, other regions
or Level-2A products, which lack band B10. Routing differences between
rules correspond to 9–15 test images; they are consistent across seeds
and budgets, but small in absolute terms. Routing budgets are imposed by
ranking the test images’ scores; a deployed system would fix a threshold
on validation data, and its realized routing rate could differ under
shift. The decision rule’s feasibility checks use worst-seed test-set
results, so its recommendations describe these splits rather than
providing unbiased estimates for choosing a deployed configuration. Data
costs are derived from a published tariff rather than measured in a
deployed two-stage pipeline. The west–east split conflates climatic,
landscape and seasonal differences. The advantage of learned routing
depends on validation patches located between the training and test
regions (Section V-D); the western validation half also contains fewer
correctable RGB errors, so distance to the target and the number of
useful training examples cannot be fully separated, and the number of
labelled target-region images the rule needs remains open. Finally, with
48 routing comparisons some significant results could arise by chance,
although the Diff-01 advantage on the west–east split holds at every
budget.

# Conclusion

Requesting all Sentinel-2 bands for every image is rarely necessary. On
EuroSAT, an RGB-first pipeline that requests the missing bands for 5–20%
of images matches or exceeds a 13-band classifier at 27–38% of its data
cost. RGB confidence is a sufficient routing signal in familiar regions;
in unseen regions, a learned deferral rule is significantly better,
provided it is fitted on labelled images from near the target region.
Future work will quantify how many labelled target-region images a
learned rule needs, and extend the analysis to other architectures,
larger and more diverse datasets, per-band acquisition decisions, and
routing rules with guaranteed accuracy under spatial shift.

# Data and Code Availability

Code, splits, per-image predictions and all results:
<https://github.com/airam-18/Dream-Shield-Duo>. Trained models:
<https://huggingface.co/alexiaherlea/eurosat-band-benchmark>.

# References

\[1\] M. Drusch, U. Del Bello, S. Carlier, O. Colin, V. Fernandez,
F. Gascon, B. Hoersch, C. Isola, P. Laberinti, P. Martimort, A. Meygret,
F. Spoto, O. Sy, F. Marchese, and P. Bargellini, “Sentinel-2: ESA’s
optical high-resolution mission for GMES operational services,” *Remote
Sensing of Environment*, vol. 120, pp. 25–36, 2012.

\[2\] P. Helber, B. Bischke, A. Dengel, and D. Borth, “EuroSAT: A novel
dataset and deep learning benchmark for land use and land cover
classification,” *IEEE Journal of Selected Topics in Applied Earth
Observations and Remote Sensing*, vol. 12, no. 7, pp. 2217–2226, 2019.

\[3\] Y. Wang, N. A. A. Braham, Z. Xiong, C. Liu, C. M. Albrecht, and
X. X. Zhu, “SSL4EO-S12: A large-scale multimodal, multitemporal dataset
for self-supervised learning in earth observation,” *IEEE Geoscience and
Remote Sensing Magazine*, vol. 11, no. 3, pp. 98–106, 2023.

\[4\] Copernicus Data Space Ecosystem, “Sentinel hub processing unit
definition.”
<https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Overview/ProcessingUnit.html>,
2025.

\[5\] W. Jitkrittum, N. Gupta, A. K. Menon, H. Narasimhan, A. S. Rawat,
and S. Kumar, “When does confidence-based cascade deferral suffice?,” in
*Advances in Neural Information Processing Systems*, 2023.

\[6\] A. Kag, I. Fedorov, A. Gangrade, P. Whatmough, and V. Saligrama,
“Efficient edge inference by selective query,” in *International
Conference on Learning Representations*, 2023.

\[7\] H.-K. Shin, K.-H. Uhm, S.-W. Jung, and S.-J. Ko,
“Multispectral-to-RGB knowledge distillation for remote sensing image
scene classification,” *IEEE Geoscience and Remote Sensing Letters*,
vol. 20, 2023.

\[8\] Y. Geifman and R. El-Yaniv, “Selective classification for deep
neural networks,” in *Advances in Neural Information Processing
Systems*, 2017.

\[9\] H. Shim, S. J. Hwang, and E. Yang, “Joint active feature
acquisition and classification with variable-size set encoding,” in
*Advances in Neural Information Processing Systems*, 2018.

\[10\] Y. Li and J. B. Oliva, “Active feature acquisition with
generative surrogate models,” in *Proceedings of the International
Conference on Machine Learning*, 2021.

\[11\] B. Uzkent and S. Ermon, “Learning when and where to zoom with
deep reinforcement learning,” in *Proceedings of the IEEE/CVF Conference
on Computer Vision and Pattern Recognition*, 2020.

\[12\] R. Panda *et al.*, “AdaMML: Adaptive multi-modal learning for
efficient video recognition,” in *Proceedings of the IEEE/CVF
International Conference on Computer Vision*, 2021.

\[13\] B. Denby, K. Chintalapudi, R. Chandra, B. Lucia, and S. Noghabi,
“Kodan: Addressing the computational bottleneck in space,” in
*Proceedings of the ACM International Conference on Architectural
Support for Programming Languages and Operating Systems*, 2023.

\[14\] T. Kattenborn, F. Schiefer, J. Frey, H. Feilhauer, M. D. Mahecha,
and C. F. Dormann, “Spatially autocorrelated training and validation
samples inflate performance assessment of convolutional neural
networks,” *ISPRS Open Journal of Photogrammetry and Remote Sensing*,
vol. 5, p. 100018, 2022.

\[15\] K. N. Clasen, L. Hackel, T. Burgert, G. Sumbul, B. Demir, and
V. Markl, “reBEN: Refined BigEarthNet dataset for remote sensing image
analysis.” arXiv:2407.03653, 2024.

\[16\] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for
image recognition,” in *Proceedings of the IEEE Conference on Computer
Vision and Pattern Recognition*, pp. 770–778, 2016.

\[17\] A. J. Stewart, C. Robinson, I. A. Corley, A. Ortiz, J. M. Lavista
Ferres, and A. Banerjee, “TorchGeo: Deep learning with geospatial data,”
*ACM Transactions on Spatial Algorithms and Systems*, vol. 11, no. 4,
pp. 1–28, 2025.

\[18\] I. Loshchilov and F. Hutter, “Decoupled weight decay
regularization,” in *Proceedings of the International Conference on
Learning Representations*, 2019.

\[19\] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna,
“Rethinking the Inception architecture for computer vision,” in
*Proceedings of the IEEE Conference on Computer Vision and Pattern
Recognition*, pp. 2818–2826, 2016.

\[20\] Q. McNemar, “Note on the sampling error of the difference between
correlated proportions or percentages,” *Psychometrika*, vol. 12, no. 2,
pp. 153–157, 1947.

\[21\] B. Efron, “Bootstrap methods: Another look at the jackknife,”
*The Annals of Statistics*, vol. 7, no. 1, pp. 1–26, 1979.
