# Clustering of Simulated Manufacturing Control Data — Semester Data Mining Project

University semester project for the **Knowledge Discovery / Data Mining** course (OZ, 2026).
The work follows the **CRISP-DM** methodology and uses the data of Kaggle's
[Tabular Playground Series — July 2022](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022).

The Kaggle task is an **unsupervised clustering problem**: every row belongs to an unknown group, the number of
groups is not given, and no labels are provided. This project looks for meaningful groups of observations, compares
several clustering algorithms, selects and interprets a final model, and adds a **predictive part** that classifies
the found clusters.

**Tools:** RapidMiner Studio (data understanding and preparation) and Python / scikit-learn (derived attributes, all
clustering models, classification and their evaluation). All processes and source code are included in this repository.

---

## 1. Project status

| Area                                                                      | Status                                                                  |
| ------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Data understanding (statistics, histograms, boxplots, correlations)       | Done (RapidMiner)                                                       |
| Data preparation (id role, Z-transformation, export of standardized data) | Done (RapidMiner)                                                       |
| Derived attributes (total, shares, concentration, dominant count, norm)   | Done (`notebooks/derived_features.ipynb`)                               |
| Feature relevance (14 informative features out of 29)                     | Done (GMM component means, K-Means centroids, η² on the final clusters) |
| K-Means                                                                   | Done (RapidMiner baseline and Python)                                   |
| Gaussian Mixture Model (GMM)                                              | Done (Python)                                                           |
| Bayesian GMM with Yeo–Johnson transformation (BGMM)                       | Done (Python)                                                           |
| Hierarchical clustering (Ward)                                            | Done (Python, 10,000-row sample)                                        |
| Common evaluation, stability, agreement between methods (k = 8)           | Done (`notebooks/evaluation.ipynb`)                                     |
| Final model selection (k = 7) and interpretation of the clusters          | Done (`notebooks/final_model.ipynb`)                                    |
| Classification of the found clusters (predictive part, section 4)         | Done (`notebooks/classification.ipynb`)                                 |
| External check of the clustering (Kaggle Adjusted Rand Index)             | **Done** (Public ARI **0.58692**, Private ARI **0.58523**)            |
| Written report (CRISP-DM document)                                        | **Done** ([Slovak PDF, 3 pages](docs/dokumentacia_CRISP_DM.pdf))          |
| Clean-up of leftover remarks in the older notebooks                       | **Done** (reference experiments distinguished from the final GMM-7)     |

Detailed numbers and interpretation: [RapidMiner/analysis.md](RapidMiner/analysis.md).

---

## 2. Dataset

**Source:** [Kaggle competition data](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022/data)
**Input file:** `data.csv` — **98,000 rows × 30 columns** (verified)

| Attribute(s)  | Description                                                        | Role                            |
| ------------- | ------------------------------------------------------------------ | ------------------------------- |
| `id`          | Unique identifier (0–97,999)                                       | Identifier, not a model feature |
| `f_00`–`f_06` | 7 continuous features (mean ≈ 0, std ≈ 1)                          | Input                           |
| `f_07`–`f_13` | 7 integer-valued features (values 0–44, std 3.7–5.9, right-skewed) | Input                           |
| `f_14`–`f_21` | 8 continuous features (mean ≈ 0, std ≈ 1)                          | Input                           |
| `f_22`–`f_28` | 7 continuous features (std 1.3–1.6)                                | Input                           |

Verified properties: no missing values, no duplicated rows, unique ids, no target column.
The feature names are anonymized, so no feature is interpreted as a real physical quantity.

**Main finding of the data analysis:** only 14 features carry cluster structure — `f_07`–`f_13` and `f_22`–`f_28`.
The other 15 features (`f_00`–`f_06`, `f_14`–`f_21`) add distance without adding structure. Clustering on the 14
features roughly doubles the Silhouette score compared with all 29 features (K-Means, k = 8: 0.075 vs 0.033). After
the final model was fitted, the share of variance explained by the cluster membership (η²) confirmed this: the 14
features have η² between 0.006 and 0.59, the other 15 at most 0.0001.

---

## 3. Problem definition (CRISP-DM: Business Understanding)

**Scenario (hypothetical).** The data are treated as simulated measurements of a manufacturing process. Grouping
the observations into similar operating states could support monitoring, the investigation of unusual states and
targeted diagnostics. Because the data are synthetic and anonymized, every operational interpretation is only
illustrative.

**Data mining (KDD) goal**

1. Explore the structure, distributions and relationships of the 29 features.
2. Prepare consistent input data for distance-based and probabilistic methods and derive new attributes.
3. Discover candidate clusters without labels, compare several algorithms and choose a final model.
4. Describe and visualize the clusters and assess how stable they are.
5. Build a classifier that assigns new observations to the found clusters.
6. Describe how the workflow could be deployed and what additional domain knowledge it would require.

**Inputs and output.** Input: the numeric features (`f_00`–`f_28`, in the final models the 14 informative ones).
Output of the clustering: a cluster assignment for every row (for GMM/BGMM also membership probabilities). Target of
the predictive part: the cluster label of the final model.

**Economic indicators.** Time spent on manual review of observations, number of cases that need manual
investigation, cost of false alarms and of missed unusual states. **No real monetary saving can be calculated from
this dataset.** The indicators are given as formulas with hypothetical assumptions. The coverage-vs-accuracy table
of the classifier (section 5) supplies the numbers: with a confidence threshold of 0.6, 87.0 % of the observations are
handled automatically and 13.0 % go to manual review, so `saving = (cases handled automatically) × (cost of one
manual review)`; the cost is an assumption.

---

## 4. Assignment requirements and how they are handled

The lecturer's assignment has three cumulative levels (10 / 15 / 20 points).

| Level | Points | Required work                                                                                                                                                                                                        |
| ----: | -----: | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|     1 |     10 | CRISP-DM; business goal and KDD goal; data understanding and preparation; at least two classification/prediction methods with comparison; evaluation (accuracy, confusion matrix, sensitivity, specificity, ROC/AUC) |
|     2 |     15 | Level 1 + one more classification/prediction method + parameter optimization                                                                                                                                         |
|     3 |     20 | Level 2 + at least two descriptive methods + visualization and interpretation                                                                                                                                        |

**Descriptive part (level 3).** Covered by four clustering methods: K-Means, GMM, BGMM and Hierarchical clustering,
with visualization (PCA, LDA, cluster profiles, heatmaps) and interpretation (`final_model.ipynb`).

**Predictive part (levels 1–2).** The dataset has **no ground-truth target**, so accuracy, sensitivity, specificity
and ROC/AUC cannot be calculated against real labels. Instead, five classifiers (Decision Tree, k-NN, Random Forest,
Logistic Regression, QDA) predict the **cluster labels of the final model** (`classification.ipynb`), with a
stratified 70/30 split, grid search with cross-validation on the training set, confusion matrices, sensitivity,
specificity and ROC/AUC on the training and the test set. The report must state clearly that this measures how well
the cluster assignment can be **reproduced and described by a model**, and not the correctness of the clusters with
respect to any true labels. This interpretation of the predictive requirement should be confirmed with the lecturer.

**Derived attributes** (required by the assignment): `derived_features.ipynb`, see section 5.

---

## 5. Methodology

### Data preparation (RapidMiner and Python)

- `id` gets the special **id** role and is excluded from the models.
- All 29 features are standardized with **Z-transformation** (`data_standartized.csv`).
- Outliers are **not removed**: 1,226 rows have at least one feature beyond 4 standard deviations, mostly in the
  integer features `f_09` and `f_12`, and rare states may be of interest.
- Feature selection is based on evidence from the models (component means of a diagonal GMM and the spread of
  K-Means centroids), not on correlations: the strongest pairwise Pearson correlation is only −0.36 (`f_08`/`f_09`).
- BGMM and the final model additionally apply a **Yeo–Johnson power transformation** to the 14 informative features,
  because `f_07`–`f_13` are right-skewed (skewness 0.44–1.18 before, at most 0.075 after).
- **Derived attributes** (`derived_features.ipynb`, exported to `data_derived.csv`): the total of the seven counts
  `int_sum = f_07 + … + f_13`, the shares `share_f_07 … share_f_13 = f_i / int_sum`, the concentration
  `int_max_share` (largest share), the dominant count `dominant_int` (index of the largest of `f_07`–`f_13`) and the
  norm of the continuous block `cont_norm = sqrt(f_22² + … + f_28²)`. Main finding: the total `int_sum` is about 50
  in every cluster (η² = 0.0003, variance/mean 1.003), so the clusters are different **compositions of a roughly
  constant total**, not different levels. The shares describe the clusters slightly better than the raw counts, but
  adding the derived attributes to the models did not improve them, so **the final model keeps the original 14
  features**; the derived attributes are used to describe and interpret the clusters.

### Models (Python)

| Method          | Notebook               | Main settings                                                                                                                                                                                         |
| --------------- | ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| K-Means         | `kMeans.ipynb`         | k = 2…15, `n_init = 10`, `max_iter = 300`, seed 42; 29 vs 14 features; final variants k = 12 (29 features) and k = 8 (14 features)                                                                    |
| GMM             | `gmm.ipynb`            | k = 2…12 × covariance type (full, tied, diag, spherical), `n_init = 3`, `reg_covar = 1e-6`; selection by BIC on a 10,000-row sample; model refitted on all rows (k = 8, full)                         |
| BGMM            | `bgmm.ipynb`           | Yeo–Johnson on 14 features, 8 components, full covariance, Dirichlet-process prior (concentration 0.01), `n_init = 3`, `max_iter = 300`                                                               |
| Hierarchical    | `hierarchical.ipynb`   | Ward linkage and Euclidean distance on a 10,000-row sample; four linkages compared on a dendrogram; k = 2…12                                                                                          |
| **Final model** | `final_model.ipynb`    | **GMM, full covariance, k = 7**, Yeo–Johnson on the 14 informative features, all rows, `n_init = 5`; k chosen from BIC, held-out likelihood, ICL, seed stability and a Dirichlet-process check        |
| Classification  | `classification.ipynb` | Decision Tree, k-NN, Random Forest, Logistic Regression, QDA predict the final cluster labels; grid search with 5-fold (3-fold on a 20,000-row subsample for k-NN and Random Forest) cross-validation |

The participant 1 RapidMiner baseline is in `RapidMiner/03_kmeans.rmp`,
with its exported metrics and cluster sizes. It uses local seed **1234**,
`max_optimization_steps = 300` and `max_runs = 10`. These historical runs use a
different feature/fit scope from the common Python comparison below; their scores
are retained separately.

### Evaluation

Ground-truth labels are not available locally, so model selection uses **internal** criteria and **stability**:
Silhouette (higher is better), Davies–Bouldin (lower), Calinski–Harabasz (higher), inertia / BIC / ICL / held-out
likelihood, a random-label baseline, stability across random seeds (ARI between runs) and agreement between
algorithms (ARI). In `evaluation.ipynb` all models are compared on **one common sample (10,000 rows)** and **one
common feature space (the 14 informative features)**; models with different k are not ranked against each other.
The classification is evaluated on a stratified 30 % test set that is used once.

**External check (Kaggle).** The user-provided Kaggle screenshot shows `submission.csv` as
**Complete (after deadline)**, with **Public ARI 0.58692** and **Private ARI 0.58523** against
the hidden competition labels. The prepared submission is the final GMM with k = 7. These are
scores transcribed from the screenshot, not retrieved through the API; the screenshot alone
does not verify that the uploaded file matches the repository file. ARI is a chance-adjusted
measure of partition agreement, not classification accuracy. The result shows partial recovery
of the hidden structure; one submitted model does not establish the best algorithm or k.

### Headline results (details in [RapidMiner/analysis.md](RapidMiner/analysis.md))

**Equal-k comparison** (k = 8, 14 informative features, 10,000 common rows):

| Model                       | Silhouette | Davies–Bouldin | Calinski–Harabasz |
| --------------------------- | ---------: | -------------: | ----------------: |
| K-Means                     |     0.0751 |          2.520 |             535.3 |
| GMM (full covariance)       |     0.0368 |          3.279 |             386.5 |
| BGMM + power transformation |     0.0308 |          3.508 |             344.0 |
| Hierarchical (Ward)         |     0.0220 |          3.227 |             330.6 |
| Random labels (baseline)    |    −0.0077 |           65.8 |               1.0 |

All real algorithms are far better than random labels, but every Silhouette is below 0.08: **the clusters overlap
strongly and are not clearly separated**. K-Means scores best on these metrics partly because they favour compact,
spherical clusters, which is what K-Means optimizes; this does not prove that it describes the data best.
Different algorithms find only partly similar partitions (ARI between methods 0.02–0.62).

**Final model (k = 7).** The BIC and the held-out likelihood have no minimum, but the gain per added cluster drops
at k = 7 (BIC gain 9,400 → **3,900** → 2,000 for k = 6, 7, 8); the ICL is lowest at k = 7 among k = 6–8; the seed-to-seed
ARI is 0.99 / **0.90** / 0.70 for k = 6 / 7 / 8, so k = 8 is not reproducible. k = 7 is therefore a justified working
choice, not a proven number of clusters. Final model: sizes 11.8–16.7 %, Silhouette 0.035, Davies–Bouldin 3.60;
17.0 % of the rows have a maximum posterior probability below 0.6. A Bayesian GMM with the same k gives almost the
same partition (ARI 0.93). The clusters are driven by the integer features `f_07`–`f_13` (η² 0.21–0.59): a different
count is high in each cluster; cluster 5 (extreme `f_09`, very low `f_08`) is the most distinct, cluster 4 the least.

**Classification of the final clusters** (test set, 29,400 rows; baseline = largest class 0.167):

| Method              | Optimized parameters                                | CV accuracy | Train accuracy | Test accuracy |   Test AUC |
| ------------------- | --------------------------------------------------- | ----------: | -------------: | ------------: | ---------: |
| Decision Tree       | gini, `max_depth = 12`, `min_samples_leaf = 1`      |       0.751 |          0.838 |         0.754 |      0.920 |
| Logistic Regression | `C = 10`                                            |       0.761 |          0.761 |         0.762 |      0.964 |
| Random Forest       | `max_depth = 20`, `min_samples_leaf = 1`, 200 trees |       0.858 |          1.000 |         0.877 |      0.990 |
| k-NN                | `n_neighbors = 61`, distance weights                |       0.876 |          1.000 |         0.901 |      0.994 |
| **QDA**             | `reg_param = 0`                                     |   **0.977** |          0.980 |     **0.978** | **0.9995** |

QDA is the best, because the labels were created by a Gaussian mixture with full covariance, whose decision
boundaries are quadratic. For QDA the sensitivity per cluster is 0.945–0.995 and the specificity 0.994–0.998; the
weakest cluster is cluster 4, the strongest cluster 5, the same as in the clustering analysis. The few errors lie
almost only where the mixture model itself was unsure. These numbers measure the **reproducibility** of the clusters,
not their correctness.

### Deployment

No production deployment is required. A plausible workflow: a new observation goes through the saved
Yeo–Johnson transformer and is assigned to a cluster either by the mixture model (`final_model.joblib`: `predict` /
`predict_proba`) or by the classifier (`best_classifier.joblib`, QDA). Predictions with a low maximum probability
(below about 0.6–0.8) are reviewed by a domain specialist: with a threshold of 0.6, 87.0 % of the observations are
handled automatically with an accuracy of 99.85 % and with 0.8, 69.1 % with an accuracy of 100.0 % (test set).
The fitted objects must be stored with `joblib` using the same scikit-learn version, and the model should be monitored
and retrained when the data distribution changes. Limitations: the data are synthetic and anonymized, the cluster
structure is weak and ground-truth labels are not available locally. Hierarchical clustering has no natural way to assign new points.

---

## 6. Repository structure

```text
.
├── README.md
├── data.csv                              # raw Kaggle data (98,000 × 30)
├── RapidMiner/
│   ├── 01_data_understanding.rmp         # import, id role, correlation matrix
│   ├── 02_data_preparation.rmp           # id role, Z-transformation
│   ├── 03_kmeans.rmp                     # participant 1 K-Means baseline
│   ├── kmeans_metrics.csv                # historical baseline metrics by k
│   ├── kmeans_cluster_sizes.csv          # historical baseline cluster sizes
│   ├── data_standartized.csv             # standardized data used by the Python notebooks
│   ├── statistics.csv                    # attribute statistics
│   ├── Correlation matrix.rmmatrix
│   ├── Histogram *.json, Boxplot *.json  # chart settings
│   └── analysis.md                       # results review
├── docs/
│   └── dokumentacia_CRISP_DM.pdf          # Slovak report, 3 pages, two figures
└── notebooks/
    ├── kMeans.ipynb                      → kmeans_labels.csv, kmeans_informative14_k8_labels.csv
    ├── gmm.ipynb                         → gmm_labels.csv
    ├── bgmm.ipynb                        → bgmm_labels.csv
    ├── hierarchical.ipynb                → hierarchical_labels.csv, hierarchical_informative14_labels.csv
    ├── evaluation.ipynb                  # common evaluation of the k = 8 models
    ├── final_model.ipynb                 → final_labels.csv, submission.csv, final_model.joblib
    ├── classification.ipynb              → model_comparison.csv, best_classifier.joblib
    └── derived_features.ipynb            → data_derived.csv
```

## 7. How to reproduce

1. **RapidMiner:** open the `.rmp` processes and change the path of the `Read CSV` operator (currently
   `C:\Users\admin\Downloads\data.csv`) to the location of `data.csv`.
2. **Python:** Python 3 with `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `joblib`, `jupyter`.
3. Run the notebooks from the `notebooks/` folder with _Restart & Run All_ in this order:
   `kMeans`, `gmm`, `bgmm`, `hierarchical` (any order), then `evaluation`, then `final_model`, and then
   `classification` and `derived_features` (both need `final_labels.csv`, `classification` also `final_model.joblib`).
   They read `../RapidMiner/data_standartized.csv` and `../data.csv`. On one CPU core `final_model`,
   `classification` and `derived_features` take a few minutes each.
4. `evaluation.ipynb` needs the label CSV files written by the other four notebooks and checks that their ids match
   the data; `final_model.ipynb` compares its result with the same files.

Random seeds: 42 for sampling, PCA, final models, data splits and the random baseline. Stability checks use seeds
1, 7, 42, 123, 1234 (K-Means in `kMeans.ipynb`, and K-Means and GMM in `evaluation.ipynb`), 0–4 (GMM in `gmm.ipynb`),
1, 7, 42, 123 (BGMM) and 1, 7, 42 (`final_model.ipynb`, `derived_features.ipynb`).

## 8. References

- [Kaggle — Tabular Playground Series, July 2022](https://www.kaggle.com/competitions/tabular-playground-series-jul-2022)
- Walter Reade and Ashley Chow. _Tabular Playground Series - Jul 2022._ Kaggle, 2022.
- CRISP-DM methodology (Business Understanding, Data Understanding, Data Preparation, Modeling, Evaluation, Deployment)
