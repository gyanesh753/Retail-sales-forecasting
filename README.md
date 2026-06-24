# Retail Sales Forecasting & Store Segmentation

A complete data mining pipeline that predicts weekly retail sales, classifies store
performance, and segments stores into behavioral clusters — built on the Walmart
Store Sales Forecasting dataset.

> Final project for **CS F415 – Data Mining**, BITS Pilani Dubai Campus
> [📄 Full Project Report](docs/Project_Report.pdf)

---

## Overview

Retail businesses generate huge volumes of transactional data every week. This
project applies three complementary data mining techniques to that data to support
real retail decision-making:

| Technique | Goal | Models Used |
|---|---|---|
| **Regression** | Predict next week's sales per store/department | Linear Regression, Ridge, Random Forest, XGBoost |
| **Classification** | Label store-weeks as Low / Medium / High performance | Decision Tree, Random Forest, XGBoost |
| **Clustering** | Group stores by sales volume & volatility | K-Means (k selected via Silhouette Score) |

The goal isn't just accuracy — it's turning raw historical sales data into
**actionable insight** for inventory, staffing and marketing decisions.

---

## Dataset

**Source:** [Walmart Store Sales Forecasting](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting) (Kaggle)

- 45 Walmart stores, weekly sales data from 2010–2012
- Fields: `Store`, `Dept`, `Date`, `Weekly_Sales`, `Temperature`, `Fuel_Price`, `CPI`, `Unemployment`, `IsHoliday`
- Four raw files merged into one modeling table: `train.csv`, `test.csv`, `stores.csv`, `features.csv`

---

## Pipeline Architecture

```mermaid
flowchart TD
    A[Raw CSVs: train, test, stores, features] --> B[Merge on Store + Date]
    B --> C[Clean IsHoliday flag, parse dates]
    C --> D[Engineer date features: Year, Month, Week, DayOfWeek]
    D --> E[Store-level aggregates: mean, std, min, max]
    E --> F[Time-aware train/val split - last 20% of dates]
    F --> G[ColumnTransformer: impute + scale + one-hot encode]
    G --> H[Regression models]
    G --> I[Classification models]
    E --> J[K-Means clustering on store aggregates]
    H --> K[Best model selected by R2]
    I --> L[Best model selected by Accuracy]
    J --> M[Best k selected by Silhouette Score]
    K --> N[Retrain on full data, predict on test set]
    N --> O[outputs/final_predictions.csv]
```

**Key design decisions:**
- **Time-aware validation** — the last 20% of dates are held out as validation
  rather than a random split, so the model is evaluated the way it would actually
  be used: predicting the future from the past.
- **Quantile-based labels** — Low/Medium/High classification bins are computed from
  the *training* sales distribution only and reused on validation/test, avoiding
  label leakage.
- **Single shared preprocessing pipeline** — the same `ColumnTransformer`
  (median imputation → scaling for numeric, most-frequent imputation → one-hot
  for categorical) feeds every model, so all models are compared on identical inputs.

---

## Results

> Numbers below are from an actual end-to-end run of `src/pipeline.py` in this repo,
> so they're fully reproducible. They differ slightly from the original project
> report (run on Google Colab) due to library version differences — the relative
> ranking of models is consistent across both runs.

### Regression — Weekly Sales Prediction

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Linear Regression | 0.118 | 14,222 | 20,620 |
| Ridge Regression | 0.118 | 14,222 | 20,620 |
| Random Forest Regressor | 0.952 | 2,601 | 4,829 |
| **XGBoost Regressor (best)** | **0.955** | **2,710** | **4,643** |

Linear models struggle badly here (R² = 0.118) because weekly sales depend on
**non-linear interactions** between store, department, season and holidays — exactly
the kind of structure tree-based ensembles capture well. XGBoost explains **95.5%**
of the variance in weekly sales.

<img src="assets/feature_importance.png" alt="Feature importance for the best regression model" width="600"/>

Store type, store-level sales volatility, and department rank as the strongest
predictors — confirming that *who you are* (which store/department) matters more
than any single week's conditions.

<img src="assets/residual_plot.png" alt="Residual plot for XGBoost regressor" width="600"/>

### Classification — Low / Medium / High Performance

| Model | Accuracy |
|---|---|
| Random Forest | 65.5% |
| Decision Tree | 88.5% |
| **XGBoost Classifier (best)** | **92.9%** |

```
              precision    recall  f1-score   support

         Low       0.94      0.95      0.94     28984
         Med       0.89      0.89      0.89     28326
        High       0.95      0.95      0.95     28499

    accuracy                           0.93     85809
```

Most misclassifications occur at the **Medium/High boundary**, which is expected
since quantile binning creates adjacent classes with naturally similar behavior.

### Clustering — Store Segmentation

K-Means was run for k = 2 to 6 on store-level aggregates (mean, std, min, max
weekly sales). k = 3 gave the highest **Silhouette Score (0.475)**, matching the
original report exactly:

<img src="assets/silhouette_scores.png" alt="Silhouette score vs number of clusters" width="500"/>

| Cluster | Avg. Weekly Sales | Volatility | Interpretation |
|---|---|---|---|
| 0 | ≈ 10,691 | Low | Low-volume, stable stores |
| 1 | ≈ 23,346 | High | High-volume, high-volatility stores |
| 2 | ≈ 16,259 | Moderate | Mid-volume, moderate-volatility stores |

This segmentation enables **differentiated inventory, staffing, and marketing
strategies** instead of a one-size-fits-all approach across all 45 stores — the
high-volatility cluster, for example, needs more responsive holiday staffing than
the stable low-volume cluster.

---

## Tech Stack

- **Python 3** — pandas, NumPy
- **scikit-learn** — pipelines, preprocessing, Linear/Ridge/Random Forest, K-Means, metrics
- **XGBoost** — gradient-boosted regression & classification
- **Matplotlib** — residual plots, feature importance, silhouette analysis

---

## Project Structure

```
retail-sales-forecasting/
├── data/                   # Raw Kaggle dataset (train, test, stores, features)
├── docs/
│   └── Project_Report.pdf  # Full written report with literature review & methodology
├── src/
│   └── pipeline.py         # End-to-end pipeline: preprocessing -> modeling -> evaluation
├── outputs/                 # Generated on run: predictions + plots (gitignored)
├── requirements.txt
└── README.md
```

---

## Running Locally

```bash
git clone https://github.com/<your-username>/retail-sales-forecasting.git
cd retail-sales-forecasting

pip install -r requirements.txt

python src/pipeline.py
```

This will:
1. Load and merge all four CSVs
2. Train and evaluate all regression and classification models
3. Run K-Means clustering with automatic k selection
4. Save predictions to `outputs/final_predictions.csv`
5. Save residual, feature importance, and silhouette plots to `outputs/`

---

## Authors

Built as a team project for CS F415 - Data Mining at BITS Pilani Dubai Campus:

- **Gyanesh Singh** - [GitHub](https://github.com/gyanesh753)
- Aman Kumar
- Rakshit Tiwari

---

## Acknowledgements

Dataset provided by Walmart via Kaggle's
[Store Sales Forecasting competition](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting).
