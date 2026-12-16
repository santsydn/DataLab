import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, calinski_harabasz_score,
                             davies_bouldin_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MAX_MB, MAX_ROWS, MAX_FEATURES = 5, 5000, 30


# A. DATA LOADING & PREPROCESSING
def load_data(path):
    if not path.lower().endswith(".csv"):
        raise ValueError("Format harus CSV.")
    if os.path.getsize(path) > MAX_MB * 1024 * 1024:
        raise ValueError("Ukuran file maksimal 5 MB.")
    df = pd.read_csv(path)
    if len(df) > MAX_ROWS:
        raise ValueError("Maksimal 5.000 baris.")
    return df


def data_info(df):
    print(df.head())
    print(f"\nObservasi: {df.shape[0]} | Variabel: {df.shape[1]}")
    print("Missing values:\n", df.isna().sum())


def check_features(features):
    if not 1 <= len(features) <= MAX_FEATURES:
        raise ValueError("Pilih 1 sampai 30 fitur.")


# Referensi: https://scikit-learn.org/1.9/auto_examples/compose/plot_column_transformer_mixed_types.html
# Perubahan: tipe kolom dideteksi otomatis, imputasi kategori pakai modus, tanpa seleksi fitur.
def make_preprocessor(X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20))]), cat),  # <- BARU
    ], sparse_threshold=0)


# B. SUPERVISED LEARNING
# Referensi: https://scikit-learn.org/1.9/auto_examples/compose/plot_column_transformer_mixed_types.html
# Referensi: https://scikit-learn.org/1.9/auto_examples/linear_model/plot_ols_ridge.html
# Referensi: https://scikit-learn.org/1.9/auto_examples/ensemble/plot_forest_importances.html
def run_supervised(df, target, features, task, algorithm, test_size=0.2, **params):
    """task: 'classification'/'regression'; algorithm: 'linear'/'random_forest'.
    'linear' = Logistic Regression (klasifikasi) atau Linear Regression (regresi)."""
    check_features(features)
    if target in features:
        raise ValueError("Target tidak boleh menjadi fitur.")
    data = df.dropna(subset=[target])
    X, y = data[features], data[target]
    if task == "regression" and not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Target regresi harus numerik.")
    if task == "classification" and not 2 <= y.nunique() <= 20:
        raise ValueError("Target klasifikasi harus punya 2-20 kelas.")
    if task == "classification" and y.value_counts().min() < 2:  # <- BARU
        raise ValueError("Setiap kelas minimal punya 2 data.")  # <- BARU

    models = {
        ("classification", "linear"): LogisticRegression,
        ("classification", "random_forest"): RandomForestClassifier,
        ("regression", "linear"): LinearRegression,
        ("regression", "random_forest"): RandomForestRegressor,
    }
    if algorithm == "random_forest":
        params.setdefault("random_state", 42)
    elif task == "classification":
        params.setdefault("max_iter", 1000)

    stratify = y if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify)
    model = Pipeline([("prep", make_preprocessor(X)),
                      ("model", models[(task, algorithm)](**params))])
    model.fit(X_train, y_train)  # preprocessing hanya belajar dari data train
    pred = model.predict(X_test)

    if task == "classification":
        kw = dict(average="weighted", zero_division=0)
        metrics = {"Accuracy": accuracy_score(y_test, pred),
                   "Precision": precision_score(y_test, pred, **kw),
                   "Recall": recall_score(y_test, pred, **kw),
                   "F1": f1_score(y_test, pred, **kw)}
    else:
        metrics = {"MAE": mean_absolute_error(y_test, pred),
                   "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                   "R2": r2_score(y_test, pred)}
    result = X_test.copy()
    result["actual"], result["predicted"] = y_test, pred
    return model, metrics, result


# Referensi: https://scikit-learn.org/1.9/auto_examples/model_selection/plot_confusion_matrix.html
def plot_supervised(result, task):
    fig, ax = plt.subplots()
    if task == "classification":
        ConfusionMatrixDisplay.from_predictions(result["actual"], result["predicted"], ax=ax)
    else:
        ax.scatter(result["actual"], result["predicted"])
        lim = [result["actual"].min(), result["actual"].max()]
        ax.plot(lim, lim, "r--")
        ax.set(xlabel="Aktual", ylabel="Prediksi")
    return fig


# C. UNSUPERVISED LEARNING
# Referensi (DBSCAN, hitung cluster & noise, Silhouette): https://scikit-learn.org/1.9/auto_examples/cluster/plot_dbscan.html
# Referensi (GMM, covariance_type & BIC): https://scikit-learn.org/1.9/auto_examples/mixture/plot_gmm_selection.html
# Referensi (K-Means): https://scikit-learn.org/1.9/auto_examples/cluster/plot_kmeans_silhouette_analysis.html
# Referensi (Davies-Bouldin, Calinski-Harabasz): https://scikit-learn.org/stable/modules/clustering.html
def run_clustering(df, features, algorithm, **params):
    """algorithm: 'kmeans' (n_clusters), 'gmm' (n_components, covariance_type),
    'dbscan' (eps, min_samples)."""
    check_features(features)
    X = make_preprocessor(df[features]).fit_transform(df[features])
    bic = None
    if algorithm == "kmeans":
        params.setdefault("n_init", 10)
        labels = KMeans(random_state=42, **params).fit_predict(X)
    elif algorithm == "gmm":  # Advanced Clustering: model-based (EM)
        gmm = GaussianMixture(random_state=42, **params).fit(X)
        labels, bic = gmm.predict(X), gmm.bic(X)  # BIC lebih kecil lebih baik
    elif algorithm == "dbscan":
        labels = DBSCAN(**params).fit_predict(X)
    else:
        raise ValueError("Algoritma tidak dikenal.")

    result = df.copy()
    result["cluster"] = labels  # -1 = noise (DBSCAN)
    mask = labels != -1
    n = len(set(labels[mask]))
    metrics = {"Jumlah cluster": n, "Jumlah noise": int((~mask).sum())}
    if bic is not None:
        metrics["BIC"] = bic
    if 2 <= n < mask.sum():  # metrik dihitung tanpa noise
        metrics["Silhouette"] = silhouette_score(X[mask], labels[mask])
        metrics["Davies-Bouldin"] = davies_bouldin_score(X[mask], labels[mask])
        metrics["Calinski-Harabasz"] = calinski_harabasz_score(X[mask], labels[mask])
    return metrics, result, X


def plot_clusters(X, labels):
    fig, ax = plt.subplots()
    two = X.shape[1] >= 2
    points = PCA(n_components=2).fit_transform(X) if two else np.c_[X, np.zeros(len(X))]
    sc = ax.scatter(points[:, 0], points[:, 1], c=labels, cmap="tab10")
    ax.legend(*sc.legend_elements(), title="Cluster")
    ax.set(xlabel="PC1" if two else "Fitur", ylabel="PC2" if two else "")
    return fig


# D. CONTOH PEMAKAIAN
if __name__ == "__main__":
    load_iris(as_frame=True).frame.to_csv("iris.csv", index=False)
    df = load_data("iris.csv")  # ganti dengan datasetmu
    data_info(df)
    features = [c for c in df.columns if c != "target"]

    for algo, p in [("linear", {"C": 1.0}), ("random_forest", {"n_estimators": 100})]:
        _, metrics, result = run_supervised(df, "target", features, "classification", algo, 0.2, **p)
        print("\n", algo, {k: round(v, 3) for k, v in metrics.items()})
        result.to_csv(f"prediksi_{algo}.csv", index=False)
        plot_supervised(result, "classification").savefig(f"supervised_{algo}.png")

    # contoh regresi
    _, metrics, _ = run_supervised(df, features[3], features[:3], "regression", "linear")
    print("\nregresi", {k: round(float(v), 3) for k, v in metrics.items()})

    for algo, p in [("kmeans", {"n_clusters": 3}), ("gmm", {"n_components": 3}),
                    ("dbscan", {"eps": 0.8, "min_samples": 5})]:
        metrics, result, X = run_clustering(df, features, algo, **p)
        print("\n", algo, {k: round(float(v), 3) for k, v in metrics.items()})
        result.to_csv(f"cluster_{algo}.csv", index=False)
        plot_clusters(X, result["cluster"]).savefig(f"cluster_{algo}.png")
