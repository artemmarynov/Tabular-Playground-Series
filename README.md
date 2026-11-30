# Clustering of Simulated Manufacturing Control Data — Semester Data Mining Project

University semester project for the **Knowledge Discovery / Data Mining** course (OZ, 2026), written by a pair of students.
The work follows the **CRISP-DM** methodology and uses the data of Kaggle's
[Tabular Playground Series — July 2022](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022).

The Kaggle task is an **unsupervised clustering problem**: every row belongs to an unknown group, the number of groups is not
given and no labels are provided. This project (1) explores and prepares the data, (2) compares four clustering algorithms,
(3) selects and interprets a final model, and (4) adds a **predictive part** in which classifiers reproduce the cluster
assignment of rows they have never seen.

**Tools:** RapidMiner Studio (data understanding, preparation, K-Means baseline) and Python / scikit-learn (derived attributes,
all clustering models, classification and evaluation). All processes and source code are included in this repository.

---

## 1. Project status

| Area                                                                             | Status | Where                                                       |
| -------------------------------------------------------------------------------- | ------ | ----------------------------------------------------------- |
| Data understanding (statistics, histograms, boxplots, correlations)              | Done   | `RapidMiner/01_data_understanding.rmp`                      |
| Data preparation (id role, Z-transformation)                                     | Done   | `RapidMiner/02_data_preparation.rmp`                        |
| Derived attributes                                                               | Done   | `notebooks/derived_features.ipynb`                          |
| Feature relevance (14 informative features out of 29)                            | Done   | GMM component means, K-Means centroids, η² (section 5)      |
| K-Means                                                                          | Done   | `RapidMiner/03_kmeans.rmp`, `notebooks/kMeans.ipynb`        |
| Gaussian Mixture Model (GMM)                                                     | Done   | `notebooks/gmm.ipynb`                                       |
| Bayesian GMM with Yeo–Johnson transformation (BGMM)                              | Done   | `notebooks/bgmm.ipynb`                                      |
| Hierarchical clustering (Ward)                                                   | Done   | `notebooks/hierarchical.ipynb` (10,000-row sample)          |
| Common evaluation, stability, agreement between methods (k = 8)                  | Done   | `notebooks/evaluation.ipynb`                                |
| Final model (GMM, k = 7) and interpretation of the clusters                      | Done   | `notebooks/final_model.ipynb`                               |
| Classification of the clusters, leakage-free hold-out protocol (predictive part) | Done   | `notebooks/classification_holdout.ipynb`                    |
| External check (Kaggle Adjusted Rand Index)                                      | Done   | Public ARI **0.58692**, Private ARI **0.58523** (section 6) |
| Written report (CRISP-DM document, Slovak)                                       | Done   | `docs/dokumentacia_CRISP_DM.pdf`                            |

Detailed numbers and interpretation: [RapidMiner/analysis.md](RapidMiner/analysis.md).

---

## 2. Dataset

**Source:** [Kaggle competition data](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022/data)
**Input file:** `data.csv` — **98,000 rows × 30 columns**

| Attribute(s)  | Description                                                        | Role                            |
| ------------- | ------------------------------------------------------------------ | ------------------------------- |
| `id`          | Unique identifier (0–97,999)                                       | Identifier, not a model feature |
| `f_00`–`f_06` | 7 continuous features (mean ≈ 0, std ≈ 1)                          | Input                           |
| `f_07`–`f_13` | 7 integer-valued features (values 0–44, std 3.7–5.9, right-skewed) | Input                           |
| `f_14`–`f_21` | 8 continuous features (mean ≈ 0, std ≈ 1)                          | Input                           |
| `f_22`–`f_28` | 7 continuous features (std 1.3–1.6)                                | Input                           |

Verified properties: no missing values, no duplicated rows, unique ids, no target column. The feature names are anonymized,
so no feature is interpreted as a real physical quantity.

**Main finding of the data analysis.** Only 14 features carry cluster structure: `f_07`–`f_13` and `f_22`–`f_28`. The other 15
features (`f_00`–`f_06`, `f_14`–`f_21`) add distance without adding structure. Clustering on the 14 features roughly doubles
the Silhouette score compared with all 29 features (K-Means, k = 8: 0.075 vs 0.033). After the final model was fitted, the
share of variance explained by cluster membership (η²) confirmed this: the 14 features have η² between 0.006 and 0.59, the
other 15 at most 0.0001.

---

## 3. Problem definition (CRISP-DM: Business Understanding)

**Scenario (hypothetical).** The data are treated as simulated measurements of a manufacturing process. Grouping the
observations into similar operating states could support monitoring, the investigation of unusual states and targeted
diagnostics. Because the data are synthetic and anonymized, every operational interpretation is only illustrative.

**Data mining (KDD) goals**

1. Explore the structure, distributions and relationships of the 29 features.
2. Prepare consistent input data for distance-based and probabilistic methods and derive new attributes.
3. Discover candidate clusters without labels, compare several algorithms and choose a final model.
4. Describe and visualize the clusters and assess how stable they are.
5. Build a classifier that assigns new observations to the found clusters.
6. Describe how the workflow could be deployed and what additional domain knowledge it would require.

**Inputs and output.** Input: the numeric features `f_00`–`f_28` (the final models use the 14 informative ones). Output of the
clustering: a cluster assignment for every row (for GMM/BGMM also membership probabilities). Target of the predictive part:
the cluster label produced by the final GMM.

**Measurable indicators.**

- Statistical (predictive part): accuracy, confusion matrix, sensitivity, specificity, ROC/AUC on the training and the test set.
- Statistical (clustering): Silhouette, Davies–Bouldin, Calinski–Harabasz, BIC, ICL, seed stability (ARI), and the external Kaggle ARI.
- Economic (hypothetical): number of manual reviews saved.
  `gross saving = number of cases × share handled automatically × cost of one manual review`, minus the cost of errors
  and of running the system. **No real monetary saving can be calculated from this dataset**; the cost values would be
  assumptions. The share handled automatically comes from the coverage-vs-accuracy table in section 5.

---

## 4. Assignment requirements and how they are handled

The lecturer's assignment has three cumulative levels (10 / 15 / 20 points).

| Level | Points | Required work                                                                                                                                                                                                        | Covered by                                                                                            |
| ----: | -----: | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
|     1 |     10 | CRISP-DM; business goal and KDD goal; data understanding and preparation; at least two classification/prediction methods with comparison; evaluation (accuracy, confusion matrix, sensitivity, specificity, ROC/AUC) | Sections 3, 5; `classification_holdout.ipynb`                                                         |
|     2 |     15 | Level 1 + one more classification/prediction method + parameter optimization                                                                                                                                         | 5 classifiers, grid search with cross-validation                                                      |
|     3 |     20 | Level 2 + at least two descriptive methods + visualization and interpretation                                                                                                                                        | K-Means, GMM, BGMM, Ward; PCA/cluster-profile visualizations and interpretation (`final_model.ipynb`) |

**Why the predictive part works on pseudo-labels.** The dataset has **no ground-truth target**, so accuracy, sensitivity,
specificity and ROC/AUC cannot be computed against real labels. Instead, five classifiers predict the **cluster labels of a
GMM** for observations the GMM never saw (see the hold-out protocol in section 5). The results measure how well a
cluster assignment can be **reproduced and described by a model**, not whether the clusters are correct. This interpretation
of the predictive requirement should be confirmed with the lecturer.

---

## 5. Methodology and results

### Data preparation

- `id` gets the special **id** role and is excluded from the models.
- All 29 features are standardized with **Z-transformation** (`RapidMiner/data_standartized.csv`).
- Outliers are **not removed**: 1,226 rows have at least one feature beyond 4 standard deviations, mostly in the integer
  features `f_12` and `f_09`, and rare states may be of interest. Skewness is handled by a transformation instead.
- Feature selection is based on evidence from the models (component means of a diagonal GMM and the spread of K-Means
  centroids), not on correlations: the strongest pairwise Pearson correlation is only −0.36 (`f_08`/`f_09`), and no feature is
  a copy of another.
- BGMM and the final model apply a **Yeo–Johnson power transformation** to the 14 informative features, because
  `f_07`–`f_13` are right-skewed (skewness 0.44–1.18 before, at most 0.075 after).
- **Derived attributes** (`derived_features.ipynb`, exported to `data_derived.csv`): the total `int_sum = f_07 + … + f_13`, the
  shares `share_f_07 … share_f_13 = f_i / int_sum`, the concentration `int_max_share`, the dominant count `dominant_int` and
  the norm `cont_norm = sqrt(f_22² + … + f_28²)`. Main finding: `int_sum` is about 50 in every cluster (η² = 0.0003), so the
  clusters are different **compositions of a roughly constant total**, not different levels. Adding the derived attributes to the
  models did not improve them, so **the final model keeps the original 14 features**; the derived attributes are used to
  describe the clusters.

### Clustering models

| Method          | Notebook             | Main settings                                                                                                                                                                                  |
| --------------- | -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| K-Means         | `kMeans.ipynb`       | k = 2…15, `n_init = 10`, `max_iter = 300`, seed 42; 29 vs 14 features; RapidMiner baseline in `03_kmeans.rmp` (seed 1234, `max_runs = 10`, `max_optimization_steps = 300`)                     |
| GMM             | `gmm.ipynb`          | k = 2…12 × covariance type (full, tied, diag, spherical), `n_init = 3`, `reg_covar = 1e-6`; BIC on a 10,000-row sample                                                                         |
| BGMM            | `bgmm.ipynb`         | Yeo–Johnson on 14 features, 8 components, full covariance, Dirichlet-process prior (concentration 0.01), `n_init = 3`, `max_iter = 300`                                                        |
| Hierarchical    | `hierarchical.ipynb` | Ward linkage, Euclidean distance, 10,000-row sample; four linkages compared on a dendrogram; k = 2…12                                                                                          |
| **Final model** | `final_model.ipynb`  | **GMM, full covariance, k = 7**, Yeo–Johnson on the 14 informative features, all rows, `n_init = 5`; k chosen from BIC, held-out likelihood, ICL, seed stability and a Dirichlet-process check |

### Evaluation of the clustering

Ground-truth labels are not available locally, so model selection uses **internal** criteria and **stability**: Silhouette
(higher is better), Davies–Bouldin (lower), Calinski–Harabasz (higher), BIC / ICL / held-out likelihood, a random-label
baseline, stability across seeds (ARI between runs) and agreement between algorithms (ARI). In `evaluation.ipynb` all models
are compared on **one common sample (10,000 rows)** and **one common feature space (14 informative features)**; models with
different k are not ranked against each other.

**Equal-k comparison** (k = 8):

| Model                       | Silhouette | Davies–Bouldin | Calinski–Harabasz |
| --------------------------- | ---------: | -------------: | ----------------: |
| K-Means                     |     0.0751 |          2.520 |             535.3 |
| GMM (full covariance)       |     0.0368 |          3.279 |             386.5 |
| BGMM + power transformation |     0.0308 |          3.508 |             344.0 |
| Hierarchical (Ward)         |     0.0220 |          3.227 |             330.6 |
| Random labels (baseline)    |    −0.0077 |           65.8 |               1.0 |

All real algorithms are far better than random labels, but every Silhouette is below 0.08: **the clusters overlap strongly and
are not clearly separated**. K-Means scores best partly because these metrics favour compact, spherical clusters, which is
what K-Means optimizes; this does not prove that it describes the data best. Different algorithms find only partly similar
partitions (ARI between methods 0.02–0.62).

**Final model (k = 7).** The BIC and the held-out likelihood have **no minimum** up to k = 12, so k is not read from a
minimum. It is chosen from three observations: the gain per added cluster drops at k = 7 (BIC gain 9,430 → **3,879** → 2,027
for k = 6, 7, 8); the ICL is lowest at k = 7 among k = 6–8; and the fit is reproducible at k = 7 (seed-to-seed ARI 0.99 / **0.90** / 0.70
for k = 6 / 7 / 8). k = 7 is therefore a justified working choice, not a proven number of clusters; k = 6 is the
conservative alternative. Final model: cluster sizes 11.8–16.7 %, Silhouette 0.035, Davies–Bouldin 3.60; 17.0 % of the rows
have a maximum posterior probability below 0.6. A Bayesian GMM with the same k gives almost the same partition (ARI 0.93).

**Interpretation.** The clusters are driven by the integer features `f_07`–`f_13` (η² 0.21–0.59): a different count is high in
each cluster. The most distinct cluster has an extreme `f_09` (≈ 17.9) and a very low `f_08` (≈ 2.0); the least distinct one is
high in `f_13` only. The continuous features `f_22`–`f_28` only refine the picture. A decision tree trained to reproduce the
labels reaches 58.6 % test accuracy at depth 4 and 70.9 % at depth 8, so the clusters cannot be described exactly by a few simple
rules. The clusters are best understood as **overlapping operating regimes**, not as sharply separated groups.

### Predictive part: classification of the cluster labels (hold-out protocol)

**Protocol.** The data are split **before anything is fitted**: stratified 70 % training (68,600 rows) / 30 % test (29,400
rows), `random_state = 42`. The Yeo–Johnson transformer and the GMM (k = 7, full covariance, `n_init = 5`) are fitted **on the
training rows only**. The test rows never influence the transformer, the mixture model or the classifiers. Their labels are
what the training-fitted GMM assigns to them, which is the situation of a **new observation** arriving after the model was
built. The labels of this protocol agree with the all-rows labels of the final model (ARI 0.953 on the test rows). Cluster
numbers are renamed by training-cluster size, so they do not match the numbering in `final_model.ipynb`.

**Parameter optimization.** Grid search with stratified cross-validation **inside the training set only**: 5-fold on all
training rows for the Decision Tree, Logistic Regression and QDA; 3-fold on a stratified 20,000-row subsample for k-NN and Random
Forest (then refitted on all training rows). Grids: tree `criterion`, `max_depth` 4–None, `min_samples_leaf` 1–50; k-NN
`n_neighbors` 15–151, `weights`; Random Forest `max_depth`, `min_samples_leaf` with 200 trees; Logistic Regression `C`; QDA
`reg_param`. The best model is chosen by cross-validated accuracy, not by the test result, and the test set is used once.
Baselines: majority class 0.1645, random guessing by class frequency 0.1449.

**Results** (test set 29,400 rows; sensitivity and specificity are one-vs-rest macro averages; AUC is one-vs-rest macro):

| Method              | Optimized parameters                                | CV accuracy | Train accuracy | Test accuracy | Sensitivity | Specificity | Train AUC | Test AUC |
| ------------------- | --------------------------------------------------- | ----------: | -------------: | ------------: | ----------: | ----------: | --------: | -------: |
| Decision Tree       | gini, `max_depth = 12`, `min_samples_leaf = 1`      |      0.7500 |         0.8401 |        0.7588 |      0.7580 |      0.9596 |    0.9759 |   0.9232 |
| Logistic Regression | `C = 0.1`                                           |      0.7598 |         0.7605 |        0.7610 |      0.7599 |      0.9601 |    0.9632 |   0.9627 |
| Random Forest       | `max_depth = 20`, `min_samples_leaf = 1`, 200 trees |      0.8553 |         0.9997 |        0.8784 |      0.8771 |      0.9796 |    1.0000 |   0.9904 |
| k-NN                | `n_neighbors = 31`, distance weights                |      0.8824 |         1.0000 |        0.8998 |      0.8958 |      0.9832 |    1.0000 |   0.9935 |
| **QDA**             | `reg_param = 0`                                     |  **0.9793** |         0.9819 |    **0.9794** |  **0.9790** |  **0.9965** |    0.9995 |   0.9995 |

- All methods are far above the baselines. QDA is clearly the best. This is expected: the labels come from a Gaussian mixture
  with full covariance, whose decision boundaries are quadratic, and QDA has the same form. The task is partly circular, and
  the high QDA score should be read as "the GMM rule can be reproduced", not as evidence that the clusters are real.
- Overfitting: the Decision Tree, Random Forest and k-NN memorize the training set (train accuracy 0.84–1.00 against test
  0.76–0.90). QDA and Logistic Regression have almost equal training and test accuracy (Logistic Regression is too simple).
  The k-NN training accuracy and AUC of 1.000 are trivial, because with distance weights every training point is its own
  nearest neighbour.
- k-NN and Random Forest were tuned on a subsample, which is why their CV scores are lower than their test scores.

**Best model (QDA), per cluster, test set:**

| Cluster | Support | Sensitivity | Specificity | Precision |    AUC |
| ------: | ------: | ----------: | ----------: | --------: | -----: |
|       0 |   4,837 |      0.9797 |      0.9947 |    0.9733 | 0.9994 |
|       1 |   4,745 |      0.9846 |      0.9959 |    0.9790 | 0.9996 |
|       2 |   4,716 |      0.9801 |      0.9968 |    0.9832 | 0.9995 |
|       3 |   4,129 |      0.9855 |      0.9967 |    0.9798 | 0.9997 |
|       4 |   3,778 |      0.9942 |      0.9980 |    0.9869 | 0.9999 |
|       5 |   3,766 |      0.9522 |      0.9954 |    0.9684 | 0.9983 |
|       6 |   3,429 |      0.9767 |      0.9982 |    0.9862 | 0.9997 |

**Where the errors are.** The classifier's accuracy depends on the confidence of the GMM that produced the label: 82.0 % for a
GMM posterior ≤ 0.5 (7.5 % of the test rows), 93.0 % for 0.5–0.6, 99.6 % for 0.6–0.7 and practically 100 % above 0.7. The
disagreements are concentrated among assignments where the mixture model itself was uncertain.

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

This is the table behind the hypothetical economic indicator: with a threshold of 0.6, about 87 % of new observations are
handled automatically and about 13 % go to manual review.

**Feature importance (Random Forest):** `f_09` 0.145, `f_12` 0.115, `f_08` 0.103, `f_07` 0.103, `f_10` 0.095, `f_11` 0.070,
`f_13` 0.060, then the continuous features 0.035–0.054. The seven integer features are the most important, consistent with the η² analysis.

---

## 6. External check (Kaggle)

The Kaggle screenshot shows `notebooks/submission.csv` as **Complete (after deadline)**:

| Public ARI | Private ARI |
| ---------: | ----------: |
|    0.58692 |     0.58523 |

The submission comes from the final GMM with k = 7 (98,000 rows, ids 0–97,999, header `Id,Predicted`). The scores were
transcribed from the screenshot, not retrieved through the API. ARI is a chance-adjusted measure of agreement with the hidden
partition, not classification accuracy. The result shows partial recovery of the hidden structure. One submitted model does
not establish that k = 7 or GMM is the best choice. The classifier accuracy in section 5 is a separate measure of reproducing
GMM labels and is not an external clustering score.

---

## 7. Deployment

No production deployment is required in this project, because the data are synthetic and anonymized and there is no real process
to connect to. A plausible workflow: a new observation goes through the saved Yeo–Johnson transformer and is assigned to a
cluster either by the mixture model (`predict` / `predict_proba`) or by the classifier (QDA). Predictions with a low maximum
probability (below about 0.6–0.8) are reviewed by a domain specialist. With a threshold of 0.6, about 87 % of the observations are
handled automatically with an accuracy of 99.94 % against the GMM labels; with 0.8 it is about 69 % with an accuracy of 100 % (test set).

For a real deployment the following would be needed: a domain expert who names and validates the clusters, a decision on
the cost of a false alarm and of a missed unusual state, monitoring of the input distribution, and retraining when it changes.
Fitted objects must be stored with `joblib` using the same scikit-learn version. Limitations: the cluster structure is weak and
overlapping, ground-truth labels are not available locally, and hierarchical clustering has no natural way to assign new points.

---

## 8. Repository structure

```text
.
├── README.md
├── data.csv                                # raw Kaggle data (98,000 × 30)
├── RapidMiner/
│   ├── 01_data_understanding.rmp           # import, id role, correlation matrix
│   ├── 02_data_preparation.rmp             # id role, Z-transformation
│   ├── 03_kmeans.rmp                       # K-Means baseline (normalization, k-means, distance performance)
│   ├── kmeans_metrics.csv                  # baseline metrics by k
│   ├── kmeans_cluster_sizes.csv            # baseline cluster sizes
│   ├── data_standartized.csv               # standardized data used by the Python notebooks
│   ├── statistics.csv                      # attribute statistics
│   ├── Correlation matrix.rmmatrix
│   ├── Histogram *.json, Boxplot *.json    # chart settings
│   └── analysis.md                         # detailed results review
├── docs/
│   └── dokumentacia_CRISP_DM.pdf           # Slovak report
└── notebooks/
    ├── kMeans.ipynb                        → kmeans_labels.csv, kmeans_informative14_k8_labels.csv
    ├── gmm.ipynb                           → gmm_labels.csv
    ├── bgmm.ipynb                          → bgmm_labels.csv
    ├── hierarchical.ipynb                  → hierarchical_labels.csv, hierarchical_informative14_labels.csv
    ├── evaluation.ipynb                    # common evaluation of the k = 8 models
    ├── final_model.ipynb                   → final_labels.csv, submission.csv, final_model.joblib
    ├── classification_holdout.ipynb        → model_comparison_holdout.csv, holdout_test_predictions.csv,
    │                                         best_classifier_holdout.joblib
    └── derived_features.ipynb              → data_derived.csv
```

**Superseded files.** An earlier version of the classification (`classification.ipynb`) fitted the Yeo–Johnson transformer and
the GMM on all 98,000 rows before splitting, so the test rows had influenced their own labels (data leakage). It is replaced by
`classification_holdout.ipynb` and is not part of this repository. `model_comparison.csv` and `best_classifier.joblib`
come from that earlier version and must not be used; every classification result in this README comes from the hold-out version.

## 9. How to reproduce

1. **RapidMiner:** open the `.rmp` processes and change the path of the `Read CSV` operator (currently
   `C:\Users\admin\Downloads\data.csv`) to the location of `data.csv`.
2. **Python:** Python 3 with `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `joblib`, `jupyter`.
3. Run the notebooks from the `notebooks/` folder with _Restart & Run All_ in this order: `kMeans`, `gmm`, `bgmm`,
   `hierarchical` (any order), then `evaluation`, then `final_model`, and then `derived_features` (needs `final_labels.csv`).
   `classification_holdout` is independent of the others: it reads only `../data.csv` and fits its own transformer and GMM
   on the training rows. `evaluation.ipynb` needs the label CSV files written by the other four clustering notebooks.
   On one CPU core, `final_model`, `classification_holdout` and `derived_features` take a few minutes each.

Random seeds: 42 for sampling, PCA, final models, data splits and the random baseline. Stability checks use several other
seeds (for example 1, 7, 42, 123, 1234 for K-Means and GMM in `evaluation.ipynb`).

## 10. References

- [Kaggle — Tabular Playground Series, July 2022](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022)
- Walter Reade and Ashley Chow. _Tabular Playground Series - Jul 2022._ Kaggle, 2022.
- CRISP-DM methodology (Business Understanding, Data Understanding, Data Preparation, Modeling, Evaluation, Deployment)
