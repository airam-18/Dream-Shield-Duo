# Is RGB Confidence Enough? Deciding When Sentinel-2 Multispectral Bands Are Worth Requesting

Code, splits, per-image predictions, and experimental results for **Team Dream Shield Duo** (*ROSPIN Satellite Data Processing Masterclass — Scientific Research Track*) by **Maria Dalia Mociar** and **Alexia-Ioana Herlea**.

- **Trained Models:** [huggingface.co/alexiaherlea/eurosat-band-benchmark](https://huggingface.co/alexiaherlea/eurosat-band-benchmark)
- **Repository:** [github.com/airam-18/Dream-Shield-Duo](https://github.com/airam-18/Dream-Shield-Duo)

---

## Overview

Requesting all 13 Sentinel-2 spectral bands for every patch multiplies data volume and processing cost (4.3× the pixel values of RGB), even when RGB alone classifies an image accurately. This project evaluates **RGB-first cascading pipelines** on **EuroSAT** (27,000 Sentinel-2 Level-1C $64 \times 64$ patches across 10 land-cover classes):

1. Classify every image using a 3-band RGB first-stage classifier ($f_R$).
2. Score images using only RGB outputs and route a fraction $r$ of images to a 4-band or 13-band second-stage classifier ($f_M$), requesting only the missing bands for routed patches.

We evaluate across two splits:
- **Random split:** Stratified 70/15/15 split (seed 42).
- **West-east spatial split:** Ordered by patch longitude within each class (western 70% train, next 15% validation, eastern 15% test; mean longitudes $4.1^\circ\text{E}$ vs. $24.4^\circ\text{E}$, ~1,400 km apart).

---

## Key Findings

- **Data cost dominates band overhead:** A 13-band request costs 4.3× RGB data and storage, whereas computation increases by only 1.22× (1.81 vs. 2.21 GMACs; ~22–24 ms/image on a 12th-gen Intel Core CPU).
- **Near-infrared captures most of the gain:** Moving from RGB to 13 bands adds **+0.72 pp** on the random split (98.56% → 99.28%) and **+2.06 pp** on the west-east split (94.72% → 96.78%). Adding a single near-infrared band (4-band: RGB + B08) recovers 76% of the 13-band gain on the random split (99.11%) and 64% on the west-east split (96.04%).
- **Familiar regions ($r = 5\%$):** Routing the 5% least confident RGB images with a 13-band second stage matches full 13-band accuracy (**99.28%**) at **27%** of the data cost. Confidence performs as well as learned deferral rules here.
- **Unseen regions ($r = 10\%\text{–}20\%$):** Learned deferral (`Diff-01`, class-balanced logistic regression on 32 RGB-output features) significantly outperforms confidence routing across budgets on the west-east split—matching 13-band accuracy at 10% routing (**96.81%** at **31%** data cost) and surpassing it at 20% routing (**97.17% vs. 96.78%** at **38%** data cost).
- **Spatial robustness of learned routing:** Refitting `Diff-01` on validation patches nearest the target (eastern half) preserves significant gains over confidence, whereas refitting on patches farthest from the target (western half) reduces AUROC (0.890 vs. 0.920) and removes statistically significant gains at 5–30% routing.

---

## Results Summary

### Single-Stage Band Configurations (Mean ± SD over 3 Seeds: 42, 43, 44)

| Split | Configuration | Accuracy (%) | Macro F1 (%) | Mean Errors (of 4,050) | Data (PU / 1,000 patches) | Storage / Patch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Random | RGB (3 bands) | $98.56 \pm 0.09$ | 98.50 | 58 | 15.6 | 24.6 KB |
| Random | 4-band (RGB + B08) | $99.11 \pm 0.04$ | 99.06 | 36 | 20.8 | 32.8 KB |
| Random | 13-band | $99.28 \pm 0.05$ | 99.26 | 29 | 67.7 | 106.5 KB |
| West-east | RGB (3 bands) | $94.72 \pm 0.00$ | 94.50 | 214 | 15.6 | 24.6 KB |
| West-east | 4-band (RGB + B08) | $96.04 \pm 0.11$ | 95.84 | 160 | 20.8 | 32.8 KB |
| West-east | 13-band | $96.78 \pm 0.29$ | 96.54 | 130 | 67.7 | 106.5 KB |

### RGB-First Cascade with 13-Band Second Stage (Mean Accuracy %)

| Routing Rule | Random 5% (27% cost) | Random 10% (31% cost) | Random 20% (38% cost) | West-East 5% (27% cost) | West-East 10% (31% cost) | West-East 20% (38% cost) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random | 98.60 | 98.63 | 98.70 | 94.82 | 94.92 | 95.13 |
| Class prior | 98.66 | 98.61 | 98.66 | 95.43 | 95.37 | 96.31 |
| Confidence | 99.28 | 99.28 | 99.28 | 95.84 | 96.44 | 96.89 |
| Learned (`Diff-Prob`) | 99.21 | 99.20 | 99.28 | 95.97 | 96.62 | 96.86 |
| Learned (`Diff-01`) | 99.23 | 99.26 | 99.25 | **96.07** | **96.81** | **97.17** |
| Oracle (upper bound) | 99.59 | 99.59 | 99.59 | 98.09 | 98.09 | 98.09 |

---

## Cost-Aware Decision Rule

We include a decision rule over 19 candidate configurations (3 single-stage band sets and 16 RGB-first cascades across 4- or 13-band second stages, confidence or `Diff-01` routing, and routing rates $r \in \{5\%, 10\%, 20\%, 30\%\}$) evaluated by relative data cost and worst-seed per-class recall:

- **Familiar region — Water, forest, urban (97% target):** `RGB` (23% relative data cost).
- **Familiar region — Agriculture (95% target) / All classes (95% target):** `RGB -> 4` with confidence routing at $r = 5\%$ (23% relative data cost).
- **Unseen region — Water, forest, urban (97% target):** `4-band` (31% relative data cost).
- **Unseen region — Urban (97% target):** `RGB -> 13` with learned (`Diff-01`) routing at $r = 5\%$ (27% relative data cost), assuming fitting data near the target region (otherwise use confidence routing).
- **Unseen region — Agriculture (95%) / All classes (95%):** Reported as *not achievable* without target-region training data (e.g., `Pasture` reaches at most 85.7% worst-seed recall across configurations).

---

## Experimental Setup & Limitations

- **Backbone & Training:** ResNet-18 initialized from TorchGeo `SSL4EO-S12` MoCo 13-band weights; bands reordered to `B01–B08, B8A, B09–B12`; reflectance scaled by $1/10{,}000$; resized to $224 \times 224$; fine-tuned for 10 epochs (AdamW, $\text{lr} = 10^{-4}$, weight decay $10^{-4}$, cosine schedule, batch size 64, label smoothing 0.1, flips and $90^\circ$ rotations, mixed precision) across seeds 42, 43, and 44 on an NVIDIA T4 GPU.
- **Limitations:** Conducted on EuroSAT Level-1C (10 classes in Europe); test routing uses fixed top-$r$ score budgets rather than a validation-calibrated threshold; spatial split conflates geography, climate, landscape, and season; feasibility checks rely on worst-seed test recall.

---

## Authors & Citation

**Maria Dalia Mociar** & **Alexia-Ioana Herlea** — Team Dream Shield Duo, ROSPIN Satellite Data Processing Masterclass (Scientific Research Track).
