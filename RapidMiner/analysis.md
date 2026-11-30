# Results Review

This document summarizes what has been verified and what the experiments of the project show.
Local experiment numbers come from
the executed notebooks in `notebooks/` or from direct checks of `data.csv` and `RapidMiner/`. Values are given at the
precision printed by the notebooks. The external Kaggle scores in section 5.5 are transcribed from a
user-provided screenshot. Completion statuses and the report link are maintained in README.

**Important limitation.** Ground-truth labels are not available locally. Silhouette, Davies–Bouldin, Calinski–Harabasz, BIC,
ICL and inertia describe compactness, separation or fit, and ARI between two algorithms only measures agreement.
**These internal metrics do not measure agreement with the hidden true clusters; the external ARI in section 5.5 does.**
The accuracy of the classifiers in section 8 measures
how well the cluster labels can be reproduced, not whether the clusters are correct.

---

## 1. Data understanding

| Check                                             | Result                                                                 |
| ------------------------------------------------- | ---------------------------------------------------------------------- |
| Shape                                             | 98,000 rows × 30 columns (`id` + 29 features)                          |
| Missing values / duplicated rows / duplicated ids | 0 / 0 / 0                                                              |
| `f_00`–`f_06`, `f_14`–`f_21`                      | mean ≈ 0, std ≈ 1                                                      |
| `f_07`–`f_13`                                     | integers, range 0–44, std 3.69 (`f_07`) to 5.90 (`f_09`), right-skewed |
| `f_22`–`f_28`                                     | continuous, std 1.31 (`f_27`) to 1.58 (`f_25`)                         |

**Correlations.** The strongest absolute Pearson correlations are weak, and all of them lie inside `f_07`–`f_13`:

| Pair            |      r |
| --------------- | -----: |
| `f_08` / `f_09` | −0.361 |
| `f_09` / `f_12` | −0.296 |
| `f_09` / `f_13` | −0.282 |
| `f_10` / `f_13` | −0.281 |
| `f_10` / `f_11` | −0.267 |

No feature is a copy of another, so no feature is removed because of correlation.

**Outliers.** 1,226 rows have at least one feature with |z| > 4, mostly in the integer features (`f_12`: 302 values,
`f_09`: 272, `f_10`: 118, `f_07`: 99, `f_13`: 78). They are kept: the integer features are right-skewed, so large values
are part of the distribution, and rare states may be of interest. Skewness is handled by the Yeo–Johnson transformation
in the BGMM and in the final model instead of by deleting rows.

**Charts.** `RapidMiner/*.json` store the settings of the histograms and boxplots (all 29 features covered by the
boxplots), not the plotted data. The completed three-page report uses the GMM profile and QDA evaluation
figures; separate exports of the RapidMiner chart settings are not included in that report.

## 2. Data preparation

- `id` has the special role _id_ in both RapidMiner processes and is excluded from the models.
- All 29 features are Z-transformed. `RapidMiner/data_standartized.csv` was checked against `data.csv`:
  all 98,000 ids are in the original order and the values equal `(raw − mean) / sample std` (largest absolute
  difference 3.6 × 10⁻¹⁴).
- The standardized file was exported separately; the RapidMiner process itself has no `Write CSV` operator, and
  the `Read CSV` path is machine-specific (`C:\Users\admin\Downloads\data.csv`).
- Derived attributes were created in `derived_features.ipynb` (section 7). The Yeo–Johnson transformation (BGMM and the
  final model) is the only non-linear transformation applied to the model inputs.

### Feature relevance

A diagonal GMM (5 components, `n_init = 3`) was fitted on all 29 standardized features on a 10,000-row sample. The standard
deviation of the component means across components measures how much a feature differs between clusters:

| Feature | Spread | Feature | Spread |
| ------- | -----: | ------- | -----: |
| `f_09`  |  0.903 | `f_22`  |  0.216 |
| `f_08`  |  0.699 | `f_26`  |  0.208 |
| `f_10`  |  0.578 | `f_27`  |  0.192 |
| `f_13`  |  0.573 | `f_25`  |  0.187 |
| `f_11`  |  0.560 | `f_23`  |  0.103 |
| `f_12`  |  0.558 | `f_28`  |  0.090 |
| `f_07`  |  0.468 | `f_24`  |  0.055 |

The 14 most relevant features are exactly `f_07`–`f_13` and `f_22`–`f_28`; the next feature (`f_04`) has a spread of 0.041.
K-Means centroids agree (k = 12, 29 features): the largest centroid spread is in `f_12`, `f_09`, `f_07`, `f_10`,
`f_13`, `f_08`, `f_11` and in `f_26`, `f_27`, `f_22`, while `f_02`, `f_06`, `f_17`, `f_18` and `f_19` differ by less than
about 0.05 between centroids.

**Quantitative importance with respect to the final clusters.** With the labels of the final model (section 5) the
share of variance explained by the cluster membership (η² = SS_between / SS_total) was computed for all 29 features. The
14 informative features are again exactly the top 14: `f_09` 0.591, `f_12` 0.410, `f_07` 0.322, `f_08` 0.308,
`f_10` 0.282, `f_11` 0.243, `f_13` 0.209, `f_23` 0.074, `f_25` 0.073, `f_27` 0.051, `f_26` 0.051, `f_22` 0.041,
`f_28` 0.014 and `f_24` 0.006, whereas none of the other 15 features exceeds η² = 0.0001. This confirms the selection
with a different procedure (the final model was fitted only on the 14 features, so the near-zero η² of the other 15 shows
that they are unrelated to the structure found).

---

## 3. Modeling results (k = 8 models)

### 3.1 K-Means (`kMeans.ipynb`)

`n_init = 10`, `max_iter = 300`, k-means++ initialization, seed 42, fitted on all 98,000 rows.
Silhouette is computed on a 10,000-row sample.

| Features |   k | Inertia | Silhouette | Davies–Bouldin | Calinski–Harabasz |
| -------- | --: | ------: | ---------: | -------------: | ----------------: |
| 29       |   2 | 2.727 M |     0.0408 |          4.708 |            4125.8 |
| 29       |   5 | 2.547 M |     0.0367 |          4.124 |            2842.5 |
| 29       |   8 | 2.467 M |     0.0328 |          4.023 |            2127.1 |
| 29       |  12 | 2.402 M |     0.0297 |          3.914 |            1633.3 |
| 29       |  15 | 2.367 M |     0.0277 |          3.895 |            1403.1 |
| 14       |   2 | 1.257 M |     0.0828 |          3.149 |            8946.4 |
| 14       |   5 | 1.077 M |     0.0804 |          2.645 |            6719.8 |
| 14       |   8 | 0.997 M |     0.0751 |          2.516 |            5257.5 |
| 14       |  12 | 0.932 M |     0.0710 |          2.411 |            4202.5 |
| 14       |  15 | 0.897 M |     0.0687 |          2.350 |            3705.7 |

(The full grid contains k = 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15; values for the omitted k lie between the shown rows.)

- Inertia falls smoothly with k and has **no clear elbow** (a gentle bend around k = 4–6).
- Davies–Bouldin falls monotonically with k, which is a known tendency on diffuse data and **not** evidence for a large
  true k. Silhouette is highest at k = 2 for both feature sets and decreases slowly.
- Removing the 15 non-informative features roughly doubles the Silhouette and lowers Davies–Bouldin from about 4.0 to
  about 2.5 at k = 8.
- Stability (k = 12, 29 features, five seeds): the inertia is almost identical (about 2.4016 M), but the pairwise ARI
  is 0.802–0.935 (mean 0.879). For k = 8 on 14 features (`evaluation.ipynb`) the stability is higher:
  ARI 0.956–0.998 (mean 0.972).
- Final partitions: k = 12 on 29 features (cluster sizes 5.9 %–10.4 %) and k = 8 on 14 features. K-Means produces
  clusters of similar size by construction.

### 3.2 Gaussian Mixture Model (`gmm.ipynb`)

Grid: k = 2…12 × covariance type {full, tied, diag, spherical}, 88 fits per feature set (`n_init = 3`,
`reg_covar = 1e-6`, 10,000-row sample). All fits converged. BIC is the selection criterion.

| Feature set | Best by BIC     |         BIC |
| ----------- | --------------- | ----------: |
| 29 features | k = 11, diag    |     804,618 |
| 14 features | **k = 8, full** | **376,359** |

Best k per covariance type on the 14 features: full k = 8 (376,359), diag k = 12 (376,987), tied k = 12 (381,821),
spherical k = 12 (386,902). BIC values of different feature sets cannot be compared with each other.

Model (k = 8, full, 14 features, all rows, `n_init = 3`): Silhouette 0.0368 (10,000-row sample),
Davies–Bouldin 3.298, Calinski–Harabasz 3,817.9, BIC 3,618,866. Cluster sizes 6.5 %–16.8 %.
Soft assignments: 20.2 % of rows have a maximum posterior probability below 0.6, 41.3 % below 0.8 and 65.8 % below 0.95.

Stability with `n_init = 1` (seeds 0–4): four runs agree (ARI 0.992–0.999) and one run (seed 2) ends in a different
partition (ARI ≈ 0.59 with the others). In `evaluation.ipynb` (seeds 1, 7, 42, 123, 1234) the pattern is the same:
min ARI 0.538, mean 0.807, and the deviating run also has the lowest log-likelihood. A single initialization can
therefore land in a poorer local optimum, and the final GMM correctly keeps the best of several initializations.

**The choice k = 8 is not supported over its neighbours.** The BIC minimum at k = 8 exists only for the full covariance
on an untransformed 10,000-row sample. A systematic comparison of k (including k = 7) with several criteria was made
in `final_model.ipynb` (section 5), which selects k = 7.

### 3.3 Bayesian GMM with power transformation (`bgmm.ipynb`)

Yeo–Johnson (`standardize=True`) on the 14 informative features: the skewness of `f_07`–`f_13` falls from 0.44–1.18
to at most 0.075; `f_22`–`f_28` are practically unchanged (λ close to 1).

Model: 8 components, full covariance, Dirichlet-process prior (concentration 0.01), `n_init = 3`, `max_iter = 300`,
converged after 115 iterations. All 8 components receive rows (3.7 %–17.6 %), so the prior did not switch off any component.

In its own transformed space: Silhouette 0.0341, Davies–Bouldin 3.462, Calinski–Harabasz 3,477.0.
Soft assignments: 16.2 % of rows below probability 0.6, 35.9 % below 0.8, 60.9 % below 0.95 (somewhat more confident
than the plain GMM). Stability over four single-initialization runs: ARI 0.875–1.000 (mean 0.937).

### 3.4 Hierarchical clustering (`hierarchical.ipynb`)

Ward linkage, Euclidean distance, **10,000-row sample** (random state 42); the dendrogram uses 2,000 rows.
Four linkages (Ward, complete, average, single) were compared on the dendrogram.

|   k | Silhouette (29 feat.) | Davies–Bouldin (29) | Silhouette (14 feat.) | Davies–Bouldin (14) |
| --: | --------------------: | ------------------: | --------------------: | ------------------: |
|   2 |                0.0472 |               3.741 |                0.0544 |               4.037 |
|   3 |                0.0179 |               5.788 |                0.0404 |               3.784 |
|   6 |                0.0059 |               6.358 |                0.0238 |               3.479 |
|   8 |                0.0025 |               6.140 |                0.0220 |               3.227 |
|  12 |                0.0008 |               5.723 |                     — |                   — |

(The 14-feature run used the same k values and ranking; only the rows shown here are listed.)

The average-rank criterion selected k = 2 in both runs. On 29 features it splits 89 % / 11 %, which isolates a small
group of extreme values (cluster 1 has high `f_09` and low `f_08`) rather than describing the overall structure; on 14
features the split is 39 % / 61 %. A stability ARI of 0.601 was measured on only 1,010 observations shared by two
random samples, so it is a rough indication. The ARI with the GMM is 0.031.

---

## 4. Common evaluation of the k = 8 models (`evaluation.ipynb`)

All models are scored on the **same 10,000 rows** and in the **same 14-feature standardized space**.

| Model                    |   k | Features trained on | Silhouette | Davies–Bouldin | Calinski–Harabasz |
| ------------------------ | --: | ------------------: | ---------: | -------------: | ----------------: |
| K-Means                  |   8 |                  14 |     0.0751 |          2.520 |             535.3 |
| K-Means                  |  12 |                  29 |     0.0692 |          2.438 |             423.0 |
| GMM (full)               |   8 |                  14 |     0.0368 |          3.279 |             386.5 |
| BGMM + power transf.     |   8 |                  14 |     0.0308 |          3.508 |             344.0 |
| Hierarchical Ward        |   8 |                  14 |     0.0220 |          3.227 |             330.6 |
| Hierarchical Ward        |   2 |                  14 |     0.0544 |          4.037 |             554.8 |
| Hierarchical Ward        |   2 |                  29 |     0.0903 |          2.496 |             542.1 |
| Random labels (baseline) |   8 |                   — |    −0.0077 |           65.8 |               1.0 |

How to read the table:

- **Only models with the same k are comparable.** Silhouette and Calinski–Harabasz tend to favour small k and
  Davies–Bouldin large k, so the k = 2 and k = 12 rows must not be ranked against the k = 8 rows.
- **K-Means is best at k = 8** on all three metrics, but these metrics favour compact, spherical clusters, which is
  exactly what K-Means optimizes. GMM was chosen by BIC and BGMM maximizes a variational bound, so their lower
  scores do not mean that they describe the data worse.
- **Every real method is far better than random labels**, so some structure exists, but all Silhouette values are
  below 0.09, which means strongly overlapping clusters.
- **The feature space matters more than the algorithm:** the 12-cluster K-Means trained on 29 features has Silhouette
  0.0297 in its own space but 0.0692 when evaluated on the 14 informative features.
- The first two principal components explain only 23.1 % of the variance (14 features), so PCA plots are illustrative.

### Agreement between methods (ARI, common rows)

| Pair                                                  |   ARI |
| ----------------------------------------------------- | ----: |
| GMM vs BGMM                                           | 0.623 |
| K-Means k = 8 (14 feat.) vs K-Means k = 12 (29 feat.) | 0.450 |
| K-Means k = 8 vs GMM                                  | 0.308 |
| Hierarchical k = 2 vs Hierarchical k = 8              | 0.277 |
| K-Means k = 8 vs BGMM                                 | 0.262 |
| K-Means k = 12 vs GMM                                 | 0.259 |

The Yeo–Johnson transformation changes the partition noticeably (GMM vs BGMM only 0.62) while the internal metrics
hardly differ, so these metrics cannot decide which version is closer to the truth. The algorithms recover partly
similar but clearly different partitions, so no single partition should be presented as the set of true clusters.

---

## 5. Choice of k and the final model (`final_model.ipynb`)

The final model is a Gaussian mixture with full covariance on the Yeo–Johnson-transformed 14 informative features.
The number of clusters is chosen from several criteria, because no single likelihood curve can decide (the likelihood
always grows with k).

### 5.1 Grid over k (fit on one random half, evaluated on the other half, `n_init = 2`)

|     k |       BIC |           ICL | Held-out log-likelihood | BIC gain vs k − 1 | Held-out gain vs k − 1 |
| ----: | --------: | ------------: | ----------------------: | ----------------: | ---------------------: |
|     4 | 1,865,527 |     1,907,516 |                 −18.988 |                 – |                      – |
|     5 | 1,852,809 |     1,897,939 |                 −18.848 |            12,718 |                  0.141 |
|     6 | 1,843,379 |     1,884,875 |                 −18.740 |             9,430 |                  0.108 |
| **7** | 1,839,500 | **1,883,823** |                 −18.694 |         **3,879** |              **0.045** |
|     8 | 1,837,473 |     1,885,154 |                 −18.665 |             2,027 |                  0.029 |
|     9 | 1,836,995 |     1,892,164 |                 −18.648 |               478 |                  0.017 |
|    10 | 1,835,028 |     1,891,258 |                 −18.619 |             1,967 |                  0.029 |
|    11 | 1,830,748 |     1,882,307 |                 −18.561 |             4,281 |                  0.057 |
|    12 | 1,828,835 |     1,883,429 |                 −18.534 |             1,913 |                  0.027 |

BIC has no minimum up to k = 12. The improvement per extra cluster shrinks clearly from k = 7 (it falls below half of
the previous step), and the later gains are irregular, most likely caused by different local optima. The ICL is lowest
at k = 7 among k = 4–10 (differences of about 0.1 %, so only a weak preference); the lower value at k = 11 again points
to unstable fits at larger k.

### 5.2 Stability of the fitting procedure (`n_init = 3`, seeds 1, 7, 42, 30,000-row sample)

|   k | ARI min | ARI mean | ARI max | Mean max posterior |
| --: | ------: | -------: | ------: | -----------------: |
|   6 |   0.988 |    0.992 |   0.995 |              0.831 |
|   7 |   0.863 |    0.903 |   0.981 |              0.822 |
|   8 |   0.600 |    0.698 |   0.814 |              0.813 |

Stability drops with k. For k = 8 the procedure does not reproduce itself, so the earlier k = 8 models rest partly on the
luck of the initialization.

### 5.3 Dirichlet-process check

A Bayesian GMM with 12 components and a sparsity prior (`weight_concentration_prior = 1e-3`) kept **all 12 components**
with a weight above 2 % in all three runs. The prior therefore neither supports nor contradicts a smaller k (the
clusters overlap too much for it to decide), and the check is not used for the decision.

### 5.4 Decision

**k = 7** (GMM, full covariance, `n_init = 5`, all 98,000 rows): the gain per added cluster falls from k = 7, the ICL is
lowest among k = 6–8, and the fit is reproducible (ARI 0.90), whereas k = 8 is not (0.70). k = 6 remains the
conservative alternative (most stable). **This is a justified working choice, not a proven number of clusters;**
the external Kaggle scores in section 5.5 assess agreement with the hidden labels, but a single submission
does not establish that k = 7 is optimal or that GMM is better than the alternative methods.

| Property of the final model                                         | Value                                                     |
| ------------------------------------------------------------------- | --------------------------------------------------------- |
| Cluster sizes                                                       | 11.8 %–16.7 % (clusters renamed so that 0 is the largest) |
| Silhouette (10,000-row sample, transformed space)                   | 0.0350                                                    |
| Davies–Bouldin / Calinski–Harabasz                                  | 3.604 / 3,846.6                                           |
| BIC (transformed space; not comparable with the BIC of `gmm.ipynb`) | 3,671,374                                                 |
| Share of rows with max posterior < 0.6 / < 0.8 / < 0.95             | 17.0 % / 37.5 % / 63.1 %                                  |
| ARI with a Bayesian GMM of the same k                               | 0.927                                                     |
| ARI with the k = 8 BGMM / k = 8 GMM                                 | 0.848 / 0.653                                             |
| ARI with K-Means k = 8 (14 feat.) / k = 12 (29 feat.)               | 0.277 / 0.233                                             |

The average own-cluster probability per cluster is 0.72–0.90. The strongest mixing is between clusters 0 and 4 (combined
off-diagonal posterior 0.19), 2 and 6 (0.15) and 2 and 4 (0.13): the clusters are best understood as **overlapping
operating regimes**, not as sharply separated groups.

### 5.5 External check against the hidden Kaggle labels

The user-provided Kaggle screenshot reports the following result for `submission.csv`:

| Submission status | Public ARI | Private ARI |
| --- | ---: | ---: |
| Complete (after deadline) | 0.58692 | 0.58523 |

The prepared repository submission comes from the final GMM with k = 7. The values above
were transcribed from the screenshot rather than retrieved through the API; the screenshot
does not independently establish file identity. ARI measures chance-adjusted agreement with
the hidden partition, not the fraction of correctly classified rows. The scores indicate partial
recovery of the true structure. They do not validate k = 7 as the true cluster count, and no
external ranking of GMM, K-Means or other k values is possible from this single submission.
The QDA test accuracy of 0.979 (section 8) remains a separate measure of reproducing GMM pseudo-labels.

---

## 6. Interpretation of the final clusters

The clusters are defined mainly by the seven integer features `f_07`–`f_13`: in each cluster a different one of them is
high (means in standard deviations of the transformed features; original means in brackets).

| Cluster |  Share | Signature                                                                                      | Notes                                    |
| ------: | -----: | ---------------------------------------------------------------------------------------------- | ---------------------------------------- |
|       0 | 16.7 % | high `f_07` (9.1), high `f_25`; low `f_10`, `f_23`                                             | overlaps most with cluster 4             |
|       1 | 16.2 % | high `f_09` (12.0), above-average `f_07`; low `f_12` (3.5)                                     |                                          |
|       2 | 16.0 % | high `f_12` (11.6); low `f_09` (4.0), `f_07` (3.7); above-average `f_22`, `f_27`               | overlaps with clusters 6 and 4           |
|       3 | 13.9 % | high `f_11` (12.4) and `f_08` (10.2); low `f_12`, `f_07`; lower `f_27`                         |                                          |
|       4 | 12.8 % | high `f_13` (10.3); no strongly low feature                                                    | least distinct, lowest confidence (0.72) |
|       5 | 12.7 % | extreme `f_09` (17.9), very low `f_08` (2.0), low `f_13`, `f_11`; lower `f_22`, `f_25`, `f_26` | most distinct cluster (confidence 0.90)  |
|       6 | 11.8 % | high `f_10` (13.1); low `f_09`, `f_11`; above-average `f_26`, `f_27`                           | overlaps with cluster 2                  |

The continuous features `f_22`–`f_28` only refine this picture. The features are anonymised, so the clusters are
described only by their feature pattern, not by a real-world meaning.

**Rules.** A decision tree trained to reproduce the labels from the original feature values reaches a test accuracy
of 58.6 % at depth 4 and 70.9 % at depth 8 (the largest cluster is only 16.7 %). The first split is `f_09 ≤ 10.5`,
followed by `f_12`, `f_07`, `f_10` and `f_08`. The accuracy grows slowly with depth, so the clusters cannot be
described exactly by a few simple rules.

## 7. Derived attributes (`derived_features.ipynb`)

Because the features are anonymised, the attributes are derived from the structure found in the data analysis.

| Attribute                   | Definition                                          |
| --------------------------- | --------------------------------------------------- |
| `int_sum`                   | `f_07 + … + f_13`                                   |
| `share_f_07` … `share_f_13` | `f_i / int_sum` (the seven shares sum to 1)         |
| `int_max_share`             | largest of the seven shares (concentration)         |
| `dominant_int`              | index of the largest of `f_07`–`f_13` (categorical) |
| `cont_norm`                 | `sqrt(f_22² + … + f_28²)`                           |

RapidMiner equivalent (_Generate Attributes_; the syntax should be checked once in the process): `int_sum = f_07 + … +
f_13`, `share_f_07 = f_07 / int_sum` (and so on), `int_max_share = max(share_f_07, …, share_f_13)`,
`cont_norm = sqrt(sqr(f_22) + … + sqr(f_28))`. The attributes are exported to `data_derived.csv`.

| Finding                                          | Result                                                                                                                                                                                    |
| ------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Total of the counts                              | mean 50.01, std 7.08, variance/mean 1.003 (as a Poisson variable); per cluster mean 49.85–50.22 and std 7.0–7.2; η² = 0.0003                                                              |
| Shares vs raw counts (η² for the final clusters) | higher for all seven: `f_09` 0.591 → 0.625, `f_12` 0.410 → 0.437, `f_07` 0.322 → 0.337, `f_08` 0.308 → 0.329, `f_10` 0.282 → 0.304, `f_11` 0.243 → 0.266, `f_13` 0.209 → 0.222            |
| Correlation of a share with its count            | 0.96–0.97 (a re-scaling, not new information)                                                                                                                                             |
| `int_max_share`                                  | η² = 0.294; highest in cluster 5 (0.384), lowest in clusters 0 and 4 (0.257 and 0.256)                                                                                                    |
| `dominant_int`                                   | η² = 0.167; most frequent dominant count per cluster: 0 → `f_07` (58 %), 2 → `f_12` (51 %), 6 → `f_10` (44 %), 5 → `f_09` (43 %), 4 → `f_13` (42 %), 3 → `f_11` (39 %), 1 → `f_09` (38 %) |
| `cont_norm`                                      | η² = 0.009; correlation with every original ≤ 0.09                                                                                                                                        |

**Main finding:** the total of the seven counts is the same (about 50) in every cluster, so the clusters are different
**compositions of a roughly constant total**, not different levels. `int_sum` is therefore a nuisance dimension (and an
exact linear combination of the originals, which makes it redundant for a mixture model with full covariance).

**Effect on the models.** (A descriptive check on the all-rows labels of the final model, in the same data on which they were
fitted; it compares attribute sets and is not the classification evaluation of section 8.)

| Attribute set             | Tree depth 4 | Tree depth 8 | Random Forest (predicting the final labels) |
| ------------------------- | -----------: | -----------: | ------------------------------------------: |
| original 14               |       0.5858 |       0.7087 |                                      0.8768 |
| shares + continuous       |       0.5892 |       0.7252 |                                      0.8787 |
| original 14 + all derived |       0.5892 |       0.7243 |                                      0.8621 |

A GMM (k = 7, full covariance) fitted on the composition (6 shares, because the seventh is determined by them, plus the
7 continuous features) gives a different partition (ARI 0.616 with the final one) with unequal sizes (25.0 %, 20.5 %,
16.5 %, 12.8 %, 10.8 %, 8.0 %, 6.4 %). Its internal metrics are slightly better (for example Silhouette 0.039 vs 0.035 in
the original space and 0.043 vs 0.039 in the share space), but its seed stability is worse (mean ARI 0.812, worst pair
0.720, against 0.903 and 0.863 for the original features). **The evidence is mixed, so the final model keeps the original
14 features;** the derived attributes are used to describe and interpret the clusters. Whether the share-based partition
is closer to the truth could only be decided by an external check.

## 8. Classification of the cluster labels — predictive part (`classification_holdout.ipynb`)

**Task.** Predict the cluster label of a GMM (k = 7, full covariance) from the 14 informative features (after a
Yeo–Johnson transformation), for observations the GMM has never seen. The Kaggle data have no target column, so the
labels are pseudo-labels: the accuracy measures how well the cluster assignment can be **reproduced** by a classifier,
not whether it is correct.

**Why this version replaces the first one.** An earlier version of the classification fitted the Yeo–Johnson transformer
and the GMM on all 98,000 rows before the split, so the later test rows had already influenced the labels they were
evaluated against (data leakage). That version is discarded, and none of its numbers are used. Its figures were
slightly different (for example QDA test accuracy 0.978, k-NN with 61 neighbours); the results below come only from the
hold-out protocol.

**Design.** The data are split **before anything is fitted**: stratified 70 % training (68,600 rows) / 30 % test
(29,400 rows), `random_state = 42`. The Yeo–Johnson transformer and the GMM (k = 7, full covariance, `n_init = 5`) are
fitted on the **training rows only**; the test labels are what the training-fitted GMM assigns to the test rows, which is the
situation of a new observation arriving after the model was built. Clusters are renamed so that 0 is the largest
training cluster, so **the numbering differs from section 6**. The labels of this protocol agree with the all-rows labels
of the final model on the test rows (ARI 0.953); train and test cluster shares are almost identical (train 11.9–16.3 %,
test 11.7–16.5 %).

Parameters are optimized by grid search with stratified cross-validation inside the training set only (accuracy
criterion): 5-fold on the whole training set for the Decision Tree, Logistic Regression and QDA, 3-fold on a stratified
20,000-row subsample for k-NN and Random Forest (then refitted on the whole training set, 200 trees). Grids: tree
`criterion`, `max_depth` 4–None, `min_samples_leaf` 1–50; k-NN `n_neighbors` 15–151 and `weights`; forest `max_depth` and
`min_samples_leaf`; Logistic Regression `C`; QDA `reg_param`. The best model is selected by cross-validated accuracy,
and the test set is used once. Baselines: largest class 0.1645, random guessing by class frequency 0.1449.

| Method              | Optimized parameters                                | CV acc. | Train acc. | Test acc. | Test balanced acc. | Test sensitivity (macro) | Test specificity (macro) | Train AUC | Test AUC |
| ------------------- | --------------------------------------------------- | ------: | ---------: | --------: | -----------------: | -----------------------: | -----------------------: | --------: | -------: |
| Decision Tree       | gini, `max_depth` 12, `min_samples_leaf` 1          |  0.7500 |     0.8401 |    0.7588 |             0.7580 |                   0.7580 |                   0.9596 |    0.9759 |   0.9232 |
| Logistic Regression | `C` 0.1                                             |  0.7598 |     0.7605 |    0.7610 |             0.7599 |                   0.7599 |                   0.9601 |    0.9632 |   0.9627 |
| Random Forest       | `max_depth` 20, `min_samples_leaf` 1, 200 trees     |  0.8553 |     0.9997 |    0.8784 |             0.8771 |                   0.8771 |                   0.9796 |    1.0000 |   0.9904 |
| k-NN                | `n_neighbors` 31, distance weights                  |  0.8824 |     1.0000 |    0.8998 |             0.8958 |                   0.8958 |                   0.9832 |    1.0000 |   0.9935 |
| **QDA**             | `reg_param` 0                                       | **0.9793** |  0.9819 | **0.9794** |        0.9790 |                   0.9790 |                   0.9965 |    0.9995 | **0.9995** |

(The macro sensitivity equals the balanced accuracy by definition. The k-NN training accuracy and AUC of 1.000 are
trivial, because with distance weights every training point is its own nearest neighbour. Fit times: QDA 0.02 s,
k-NN 0.001 s, Logistic Regression 0.24 s, Decision Tree 0.62 s, Random Forest 26 s.)

- **All methods are far above the baselines.** QDA is clearly the best (selected by the cross-validated accuracy, not by
  the test result). This is expected: the labels were created by a Gaussian mixture with full covariance, whose
  decision boundaries are quadratic, and QDA has the same form. Trees (axis-parallel splits) and the linear model
  approximate such boundaries badly. The task is therefore partly circular: a high QDA score says that the GMM rule can be
  reproduced, not that the clusters are real.
- **Overfitting.** QDA (train 0.982, test 0.979) and Logistic Regression (0.761 / 0.761) have almost equal training and
  test accuracy; Logistic Regression is too simple. The Decision Tree (8-point gap), the Random Forest and k-NN memorize
  the training set.
- **Caveats of the optimization.** k-NN and the forest were tuned on a subsample, which is why their CV scores are
  lower than their test scores. The grids were widened compared with the first version so that no
  best value lies on a grid edge, except `min_samples_leaf = 1` for the tree and the forest, which is the lowest value
  tried. These caveats cannot change the ranking, because the gap between QDA and the next method is about 8 points.

**Best model (QDA), test set, per cluster** (training-based numbering):

| Cluster | Support | Sensitivity | Specificity | Precision |    AUC |
| ------: | ------: | ----------: | ----------: | --------: | -----: |
|       0 |   4,837 |      0.9797 |      0.9947 |    0.9733 | 0.9994 |
|       1 |   4,745 |      0.9846 |      0.9959 |    0.9790 | 0.9996 |
|       2 |   4,716 |      0.9801 |      0.9968 |    0.9832 | 0.9995 |
|       3 |   4,129 |      0.9855 |      0.9967 |    0.9798 | 0.9997 |
|       4 |   3,778 |      0.9942 |      0.9980 |    0.9869 | 0.9999 |
|       5 |   3,766 |      0.9522 |      0.9954 |    0.9684 | 0.9983 |
|       6 |   3,429 |      0.9767 |      0.9982 |    0.9862 | 0.9997 |

The weakest cluster is cluster 5 (sensitivity 0.952) and the strongest is cluster 4 (0.994). Because the clusters are
renumbered by training size, they cannot be matched to the cluster numbers of section 6 by index.

**Where the errors are.** The accuracy of the QDA by the confidence of the mixture model that produced the label:

| Max posterior of the GMM | Classifier accuracy | Share of test rows |
| ------------------------ | ------------------: | -----------------: |
| 0.0–0.5                  |              0.8197 |              7.5 % |
| 0.5–0.6                  |              0.9298 |              9.4 % |
| 0.6–0.7                  |              0.9958 |              9.6 % |
| 0.7–0.8                  |              0.9997 |             10.9 % |
| 0.8–1.0                  |              1.0000 |             62.5 % |

The disagreements are concentrated among assignments where the mixture model itself was uncertain. This pattern does
not establish the only cause of classifier errors, nor correctness against real labels.

**Selective prediction** (the classifier's own maximum probability as a confidence score, test set):

| Threshold | Coverage (handled automatically) | Accuracy on accepted | Sent to manual review |
| --------: | -------------------------------: | -------------------: | --------------------: |
|      0.00 |                          100.0 % |              97.94 % |                 0.0 % |
|      0.50 |                           94.9 % |              99.03 % |                 5.1 % |
|      0.60 |                           87.0 % |              99.94 % |                13.0 % |
|      0.70 |                           78.9 % |             100.00 % |                21.1 % |
|      0.80 |                           69.3 % |             100.00 % |                30.7 % |
|      0.90 |                           56.2 % |             100.00 % |                43.8 % |
|      0.95 |                           45.3 % |             100.00 % |                54.7 % |

This is the table from which the hypothetical economic indicator is derived: with a threshold of 0.6, 10,000 new
observations leave about 1,300 manual reviews, so the saving is about `8,700 × cost of one manual review` (the cost is
an assumption, because the data are synthetic). The accuracy here is agreement with the GMM labels.

**Feature importance in the Random Forest:** `f_09` 0.145, `f_12` 0.115, `f_08` 0.103, `f_07` 0.103, `f_10` 0.095,
`f_11` 0.070, `f_13` 0.060, then the continuous features 0.035–0.054 (`f_23` highest). The seven integer features are the
most important, in almost the same order as the η² order in section 2 (only `f_07` and `f_08` swap, and they are tied).

---

## 9. Conclusions

1. The data contain weak, overlapping structure concentrated in `f_07`–`f_13` and `f_22`–`f_28`. The other 15 features
   are unrelated to the clusters (η² ≤ 0.0001).
2. The clusters are different **compositions of an approximately constant total** of the seven integer counts, not
   different levels; this was found through the derived attributes.
3. The final model is a Gaussian mixture with full covariance and **k = 7** on the Yeo–Johnson-transformed 14 features.
   k = 7 is a justified working choice (diminishing gain per cluster, lowest ICL, reproducible fit), not a validated
   true number of clusters; k = 8 is not reproducible, and k = 6 is the conservative alternative.
4. K-Means is the most reproducible algorithm in the k = 8 comparison but finds a different partition than the
   probabilistic models (ARI 0.23–0.31 with the final model and the GMM); GMM and BGMM agree (ARI 0.62–0.93).
   Hierarchical clustering on a sample did not find a useful structure and mainly isolates extreme observations.
5. The cluster labels can be reproduced for unseen rows by a classifier with a test accuracy of 0.979 (QDA, AUC 0.9995,
   leakage-free hold-out protocol); the errors lie in the overlap region. This measures reproducibility, not
   correctness, and the high QDA score is partly expected because the labels come from a Gaussian mixture.
6. The external Kaggle check is complete: Public ARI 0.58692 and Private ARI 0.58523,
   transcribed from the user-provided screenshot. This shows partial agreement with the hidden
   labels; it does not establish the best method or k. QDA accuracy is not an external clustering score.
