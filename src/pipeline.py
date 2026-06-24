# ============================================
# 🧩 Retail Sales Forecasting & Store Segmentation Pipeline
# ============================================
# Run locally with: pip install -r requirements.txt
# Then:             python src/pipeline.py

import warnings, time, os
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, classification_report, silhouette_score
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.base import clone
from xgboost import XGBRegressor, XGBClassifier


# ============================================================
# Global Config
# ============================================================
RANDOM_STATE = 42
TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
STORES_PATH = "data/stores.csv"
FEATURES_PATH = "data/features.csv"

VALIDATION_FRACTION = 0.2   # last 20% of dates used as validation
RF_SAMPLE_FRAC = 0.5        # Random Forest subsamples 50% of train rows


# ============================================================
# 📊 Data Loading & Preprocessing
# ============================================================
def load_and_preprocess(train_path, test_path, stores_path, features_path):
    print("Loading data...")
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)
    stores   = pd.read_csv(stores_path)
    features = pd.read_csv(features_path)

    # --- Merge datasets ---
    train_df = train_df.merge(stores, on="Store", how="left")
    test_df  = test_df.merge(stores, on="Store", how="left")

    train_df = train_df.merge(features, on=["Store", "Date"], how="left")
    test_df  = test_df.merge(features, on=["Store", "Date"], how="left")

    # --- Handle 'IsHoliday' consistently ---
    def unify_is_holiday(df):
        if "IsHoliday" in df.columns:
            col = "IsHoliday"
        elif "IsHoliday_x" in df.columns:
            col = "IsHoliday_x"
        elif "IsHoliday_y" in df.columns:
            col = "IsHoliday_y"
        else:
            df["IsHoliday"] = 0
            return df

        df["IsHoliday"] = df[col].astype(int)
        for c in ["IsHoliday_x", "IsHoliday_y"]:
            if c in df.columns and c != "IsHoliday":
                df = df.drop(columns=c)
        return df

    train_df = unify_is_holiday(train_df)
    test_df  = unify_is_holiday(test_df)

    # --- Date features ---
    for df in [train_df, test_df]:
        df["Date"] = pd.to_datetime(df["Date"])
        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month
        df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
        df["DayOfWeek"] = df["Date"].dt.dayofweek

    # --- Store-level statistics (from full train_df) ---
    agg = train_df.groupby("Store")["Weekly_Sales"].agg(["mean", "std", "min", "max"]).reset_index()
    agg.columns = ["Store", "Store_Mean", "Store_Std", "Store_Min", "Store_Max"]
    train_df = train_df.merge(agg, on="Store", how="left")
    test_df  = test_df.merge(agg, on="Store", how="left")

    print(f"✅ Train: {train_df.shape}, Test: {test_df.shape}")
    return train_df, test_df


# ============================================================
# ⚙️ Metrics & Label Binning
# ============================================================
def evaluate_regression(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def compute_sales_bins(y_train, bins=3):
    y_train = pd.Series(y_train)
    _, bin_edges = pd.qcut(
        y_train,
        q=bins,
        retbins=True,
        duplicates="drop"   # avoids errors when quantiles are identical
    )
    return bin_edges


def apply_sales_bins(y, bin_edges):
    labels = list(range(len(bin_edges) - 1))
    return pd.cut(
        y,
        bins=bin_edges,
        labels=labels,
        include_lowest=True
    ).astype(int)


# ============================================================
# 🌀 Clustering with Multiple k and Business Interpretation
# ============================================================
def run_clustering(train_df):
    print("\nRunning Store Clustering...")

    feats = ["Store_Mean", "Store_Std", "Store_Max", "Store_Min"]
    stores = train_df.groupby("Store")[feats].mean()

    stores_imputed = stores.fillna(stores.median())

    scaler = StandardScaler()
    Xs = scaler.fit_transform(stores_imputed)

    silhouette_scores = {}
    best_k = None
    best_score = -1
    best_labels = None

    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE)
        labels = km.fit_predict(Xs)
        score = silhouette_score(Xs, labels)
        silhouette_scores[k] = score
        print(f"  k={k} → silhouette={score:.3f}")
        if score > best_score:
            best_score = score
            best_k = k
            best_labels = labels

    stores_imputed["Cluster"] = best_labels
    cluster_summary = stores_imputed.groupby("Cluster")[feats].mean()

    # Business-style interpretation
    cluster_descriptions = {}
    overall_mean = cluster_summary["Store_Mean"].mean()
    overall_std = cluster_summary["Store_Std"].mean()

    for cluster_id, row in cluster_summary.iterrows():
        mean_sales = row["Store_Mean"]
        std_sales = row["Store_Std"]

        if mean_sales > overall_mean * 1.10:
            volume = "High-volume"
        elif mean_sales < overall_mean * 0.90:
            volume = "Low-volume"
        else:
            volume = "Mid-volume"

        if std_sales > overall_std * 1.10:
            volatility = "High-volatility"
        elif std_sales < overall_std * 0.90:
            volatility = "Stable"
        else:
            volatility = "Moderate-volatility"

        description = (
            f"{volume}, {volatility} stores "
            f"(avg sales ≈ {mean_sales:,.0f}, std ≈ {std_sales:,.0f})"
        )
        cluster_descriptions[cluster_id] = description

    print(f"\nBest k (by silhouette): {best_k} (score={best_score:.3f})")
    print("\nCluster Means:")
    print(cluster_summary)

    print("\nCluster Interpretations:")
    for cid, desc in cluster_descriptions.items():
        print(f"  Cluster {cid}: {desc}")

    # Visualization 3: Silhouette vs k
    ks = sorted(silhouette_scores.keys())
    scores = [silhouette_scores[k] for k in ks]
    plt.figure()
    plt.plot(ks, scores, marker="o")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette score")
    plt.title("Silhouette Score vs k (Store Clustering)")
    plt.grid(True)
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/silhouette_scores.png", bbox_inches="tight")
    plt.show()

    return stores_imputed, cluster_summary, silhouette_scores, best_k, cluster_descriptions


# ============================================================
# 🧠 Interpretation Helper
# ============================================================
def interpret_results(
    reg_results,
    class_results,
    best_reg_name,
    best_clf_name,
    clusters_df,
    cluster_summary,
    silhouette_scores,
    best_k,
    cluster_descriptions,
    version_name,
):
    print(f"\n\n🧠 === MODEL INTERPRETATION SUMMARY ({version_name}) ===\n")

    best_reg = reg_results[best_reg_name]
    print(f"📈 Best Regression Model: {best_reg_name} (R²={best_reg['R2']:.3f})\n")
    print("Regression models:")
    for m, v in reg_results.items():
        print(
            f"  {m:<15} → R²={v['R2']:.3f} | "
            f"MAE={v['MAE']:.0f} | RMSE={v['RMSE']:.0f}"
        )

    best_clf_acc = class_results[best_clf_name]
    print(f"\n🎯 Best Classifier: {best_clf_name} (Accuracy={best_clf_acc*100:.2f}%)\n")
    print("Classification models:")
    for m, a in class_results.items():
        print(f"  {m:<15} → {a*100:.2f}%")

    print("\n🌀 Clustering (Store Segmentation):")
    print(f"  Tested k values and silhouette scores: {silhouette_scores}")
    print(f"  Best k = {best_k}")

    print("\n  Cluster-level stats:")
    print(cluster_summary)

    print("\n  Business interpretation:")
    for cid, desc in cluster_descriptions.items():
        print(f"    Cluster {cid}: {desc}")


# ============================================================
# 🚀 Main Pipeline
# ============================================================
def main():
    # Load data
    train_df, test_df = load_and_preprocess(
        TRAIN_PATH, TEST_PATH, STORES_PATH, FEATURES_PATH
    )

    # Time-aware sorting
    train_df = train_df.sort_values("Date").reset_index(drop=True)

    feature_cols = [c for c in train_df.columns if c not in ["Weekly_Sales", "Date"]]
    X_full = train_df[feature_cols]
    y_full = train_df["Weekly_Sales"]

    # Time-based split
    unique_dates = np.sort(train_df["Date"].unique())
    cutoff_index = int(len(unique_dates) * (1 - VALIDATION_FRACTION))
    cutoff_date = unique_dates[cutoff_index]

    train_mask = train_df["Date"] < cutoff_date
    val_mask = ~train_mask

    X_train, y_train = X_full[train_mask], y_full[train_mask]
    X_val, y_val = X_full[val_mask], y_full[val_mask]

    print("\nTime-aware split:")
    print(f"  Train dates: {train_df.loc[train_mask, 'Date'].min()} → {train_df.loc[train_mask, 'Date'].max()}")
    print(f"  Val   dates: {train_df.loc[val_mask, 'Date'].min()} → {train_df.loc[val_mask, 'Date'].max()}")
    print(f"  Train size: {X_train.shape[0]}, Val size: {X_val.shape[0]}")

    # Preprocessing
    num_cols = X_full.select_dtypes(include=[np.number]).columns
    cat_cols = X_full.select_dtypes(exclude=[np.number]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    # ========================================================
    # REGRESSION MODELS + Residuals + Feature Importance
    # ========================================================
    reg_models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_split=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBRegressor": XGBRegressor(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
    }

    reg_results = {}
    reg_pipes = {}

    for name, model in reg_models.items():
        print(f"\nTraining regression model: {name}...")
        start = time.time()

        if "RandomForest" in name:
            Xs = X_train.sample(frac=RF_SAMPLE_FRAC, random_state=RANDOM_STATE)
            ys = y_train.loc[Xs.index]
        else:
            Xs, ys = X_train, y_train

        pipe = Pipeline([
            ("preprocess", preprocessor),
            ("model", model),
        ])
        pipe.fit(Xs, ys)
        y_pred = pipe.predict(X_val)
        metrics = evaluate_regression(y_val, y_pred)
        reg_results[name] = metrics
        reg_pipes[name] = pipe

        print(f"  {name} metrics: {metrics} | Time: {time.time() - start:.2f}s")

    best_reg_name = max(reg_results.items(), key=lambda kv: kv[1]["R2"])[0]
    best_reg_pipe = reg_pipes[best_reg_name]
    print(f"\n🏆 Best regression model (by R²): {best_reg_name}")

    # Residual plot
    print("\nCreating residual plot for best regression model...")
    y_val_pred_best = best_reg_pipe.predict(X_val)
    residuals = y_val - y_val_pred_best

    plt.figure()
    plt.scatter(y_val_pred_best, residuals, alpha=0.5)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted Weekly Sales")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title(f"Residual Plot - {best_reg_name}")
    plt.grid(True)
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/residual_plot.png", bbox_inches="tight")
    plt.show()

    # Feature importance
    print("Creating feature importance plot for best regression model...")
    preprocess_fitted = best_reg_pipe.named_steps["preprocess"]
    model_fitted = best_reg_pipe.named_steps["model"]

    try:
        feature_names = preprocess_fitted.get_feature_names_out()
    except:
        feature_names = np.array(
            [f"feat_{i}" for i in range(preprocess_fitted.transform(X_train).shape[1])]
        )

    if hasattr(model_fitted, "feature_importances_"):
        importances = model_fitted.feature_importances_
    elif hasattr(model_fitted, "coef_"):
        coefs = model_fitted.coef_
        if getattr(coefs, "ndim", 1) > 1:
            coefs = coefs[0]
        importances = np.abs(coefs)
    else:
        importances = None

    if importances is not None:
        N = min(15, len(importances))
        idx = np.argsort(importances)[-N:][::-1]
        top_features = feature_names[idx]
        top_importances = importances[idx]

        plt.figure()
        plt.barh(top_features, top_importances)
        plt.gca().invert_yaxis()
        plt.xlabel("Importance")
        plt.title(f"Top {N} Features - {best_reg_name}")
        plt.tight_layout()
        plt.savefig("outputs/feature_importance.png", bbox_inches="tight")
        plt.show()
    else:
        print("Model does not expose feature importance; skipping plot.")

    # ========================================================
    # CLASSIFICATION MODELS
    # ========================================================
    print("\nPreparing classification labels (Low/Med/High) based on TRAIN bins...")
    bin_edges = compute_sales_bins(y_train, bins=3)
    y_train_cls = apply_sales_bins(y_train, bin_edges)
    y_val_cls = apply_sales_bins(y_val, bin_edges)

    clf_models = {
        "DecisionTree": DecisionTreeClassifier(max_depth=12, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_split=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBClassifier": XGBClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
    }

    class_results = {}
    best_clf_name = None
    best_clf_acc = -1.0
    best_clf_pred = None

    for name, clf in clf_models.items():
        print(f"\nTraining classifier: {name}...")
        start = time.time()

        if "RandomForest" in name:
            Xs = X_train.sample(frac=RF_SAMPLE_FRAC, random_state=RANDOM_STATE)
            ys = y_train_cls.loc[Xs.index]
        else:
            Xs, ys = X_train, y_train_cls

        pipe = Pipeline([
            ("preprocess", preprocessor),
            ("model", clf),
        ])
        pipe.fit(Xs, ys)
        y_pred = pipe.predict(X_val)
        acc = accuracy_score(y_val_cls, y_pred)
        class_results[name] = acc

        if acc > best_clf_acc:
            best_clf_acc = acc
            best_clf_name = name
            best_clf_pred = y_pred

        print(f"  {name} Accuracy: {acc:.3f} | Time: {time.time() - start:.2f}s")

    print(f"\n🏆 Best classifier: {best_clf_name} (Accuracy={best_clf_acc:.3f})")

    # Dynamically adapt names if fewer than 3 bins
    n_classes = len(bin_edges) - 1
    target_names = ["Low", "Med", "High"][:n_classes]

    print(f"\nClassification report for BEST classifier ({best_clf_name}):")
    print(classification_report(
        y_val_cls,
        best_clf_pred,
        target_names=target_names,
        zero_division=0
    ))

    # ========================================================
    # CLUSTERING
    # ========================================================
    clusters_df, cluster_summary, silhouette_scores, best_k, cluster_descriptions = run_clustering(train_df)

    # ========================================================
    # FINAL TRAINING ON FULL DATA + TEST PREDICTIONS
    # ========================================================
    print("\nRetraining best regression model on FULL training data and predicting TEST...")

    best_reg_estimator = clone(reg_models[best_reg_name])

    final_reg_pipe = Pipeline([
        ("preprocess", preprocessor),
        ("model", best_reg_estimator),
    ])

    final_reg_pipe.fit(X_full, y_full)

    test_features = test_df[feature_cols]
    test_preds = final_reg_pipe.predict(test_features)

    test_df["Predicted_Weekly_Sales"] = test_preds
    output_cols = ["Store", "Dept", "Date", "Predicted_Weekly_Sales"]
    os.makedirs("outputs", exist_ok=True)
    test_df[output_cols].to_csv("outputs/final_predictions.csv", index=False)
    print("✅ Saved outputs/final_predictions.csv")

    # Summary
    interpret_results(
        reg_results=reg_results,
        class_results=class_results,
        best_reg_name=best_reg_name,
        best_clf_name=best_clf_name,
        clusters_df=clusters_df,
        cluster_summary=cluster_summary,
        silhouette_scores=silhouette_scores,
        best_k=best_k,
        cluster_descriptions=cluster_descriptions,
        version_name="Time-Aware Sales Forecasting Pipeline",
    )


# ======================
# 🔥 Run the whole thing
# ======================
main()
