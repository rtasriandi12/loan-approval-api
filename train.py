"""
train.py - Melatih & mengevaluasi model klasifikasi persetujuan pinjaman.

Langkah:
  1. Baca dataset Loan Prediction (Kaggle) dari folder data/
  2. Ringkas kondisi data (jumlah baris, nilai kosong, sebaran kelas)
  3. Bandingkan beberapa model dengan 5-fold cross-validation (data latih 80%)
  4. Evaluasi model terpilih pada data uji (20%) dan bandingkan dengan baseline
  5. Simpan pipeline ke model/loan_model.pkl dan metrik ke model/metrics.json

Jalankan:
    python train.py
    python train.py --data data/nama_file_lain.csv
"""

import argparse
import json
import platform
import re
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_COLUMNS,
    TARGET_COLUMN,
    add_features,
    feature_label,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_DATA_PATH = DATA_DIR / "loan_train.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "loan_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
THRESHOLD = 0.5  # peluang disetujui >= 0.5 -> "Disetujui"
SELECTION_METRIC = "f1_macro"
LABEL_NAMES = ["Ditolak (N)", "Disetujui (Y)"]  # urutan sesuai kode kelas 0, 1


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def find_dataset(path_arg: str | None) -> Path:
    """Cari file dataset: argumen --data, lalu data/loan_train.csv,
    lalu CSV apa pun di folder data/ yang memiliki kolom Loan_Status."""
    if path_arg:
        path = Path(path_arg)
        if not path.exists():
            sys.exit(f"[ERROR] File tidak ditemukan: {path}")
        return path
    if DEFAULT_DATA_PATH.exists():
        return DEFAULT_DATA_PATH
    for candidate in sorted(DATA_DIR.glob("*.csv")):
        if TARGET_COLUMN in pd.read_csv(candidate, nrows=0).columns:
            return candidate
    sys.exit(
        "[ERROR] Dataset belum ada. Unduh file train dari Kaggle "
        "(lihat data/README.md) lalu simpan sebagai data/loan_train.csv"
    )


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in RAW_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        sys.exit(f"[ERROR] Kolom berikut tidak ada di dataset: {missing}")
    return df


def summarize(df: pd.DataFrame) -> dict:
    status = df[TARGET_COLUMN].value_counts(dropna=False)
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": {c: int(n) for c, n in df.isna().sum().items() if n > 0},
        "class_distribution": {str(k): int(v) for k, v in status.items()},
    }


# ----------------------------------------------------------------------------
# 2. Pipeline & kandidat model
# ----------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    binary = SimpleImputer(strategy="most_frequent")
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("bin", binary, BINARY_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def build_pipeline(classifier) -> Pipeline:
    """Pipeline lengkap: rekayasa fitur -> imputasi/encoding/scaling -> model.
    Karena semuanya satu pipeline, API cukup mengirim data mentah."""
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("preprocess", build_preprocessor()),
            ("model", classifier),
        ]
    )


def candidate_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Logistic Regression (balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=2, learning_rate=0.05, random_state=RANDOM_STATE
        ),
    }


# ----------------------------------------------------------------------------
# 3. Evaluasi
# ----------------------------------------------------------------------------
def evaluate(y_true, y_pred, y_score) -> dict:
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "per_class": {
            name: {
                "precision": round(float(report[name]["precision"]), 4),
                "recall": round(float(report[name]["recall"]), 4),
                "f1": round(float(report[name]["f1-score"]), 4),
                "support": int(report[name]["support"]),
            }
            for name in LABEL_NAMES
        },
        "confusion_matrix": {"labels": LABEL_NAMES, "matrix": matrix.tolist()},
    }


def top_features(pipeline: Pipeline, n: int = 8) -> list[dict]:
    """Fitur paling berpengaruh: |koefisien| (model linear) atau feature_importances_ (tree)."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values, signs = model.feature_importances_, None
    elif hasattr(model, "coef_"):
        values, signs = np.abs(model.coef_[0]), np.sign(model.coef_[0])
    else:
        return []
    order = np.argsort(values)[::-1][:n]
    result = []
    for i in order:
        item = {
            "feature": str(names[i]),
            "label": feature_label(str(names[i])),
            "importance": round(float(values[i]), 4),
        }
        if signs is not None:
            item["direction"] = (
                "menaikkan peluang disetujui" if signs[i] > 0 else "menurunkan peluang disetujui"
            )
        result.append(item)
    return result


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


# ----------------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Latih model persetujuan pinjaman")
    parser.add_argument("--data", help="Path file CSV dataset (default: data/loan_train.csv)")
    args = parser.parse_args()

    data_path = find_dataset(args.data)
    df = load_dataset(data_path)
    summary = summarize(df)

    print("=" * 70)
    print("RINGKASAN DATASET")
    print("=" * 70)
    print(f"File          : {data_path.name}")
    print(f"Ukuran        : {summary['rows']} baris x {summary['columns']} kolom")
    total = sum(summary["class_distribution"].values())
    dist = ", ".join(f"{k}={v} ({v / total:.1%})" for k, v in summary["class_distribution"].items())
    print(f"Sebaran kelas : {dist}")
    print(
        "Nilai kosong  : "
        + (", ".join(f"{k} {v}" for k, v in summary["missing_values"].items()) or "-")
    )

    data = df.dropna(subset=[TARGET_COLUMN])
    y = (data[TARGET_COLUMN].astype(str).str.strip().str.upper() == "Y").astype(int)
    X = data[RAW_COLUMNS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # --- Perbandingan model dengan cross-validation -------------------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro", "roc_auc": "roc_auc"}
    candidates = candidate_models()
    cv_results = {}

    print()
    print("=" * 70)
    print(f"PERBANDINGAN MODEL (5-fold CV pada data latih, n={len(X_train)})")
    print("=" * 70)
    print(f"{'Model':<34}{'Akurasi':>11}{'F1-macro':>11}{'ROC-AUC':>11}")
    for name, classifier in candidates.items():
        scores = cross_validate(
            build_pipeline(classifier), X_train, y_train, cv=cv, scoring=scoring
        )
        cv_results[name] = {
            metric: {
                "mean": round(float(np.mean(scores[f"test_{metric}"])), 4),
                "std": round(float(np.std(scores[f"test_{metric}"])), 4),
            }
            for metric in scoring
        }
        row = cv_results[name]
        print(
            f"{name:<34}"
            f"{row['accuracy']['mean']:>11.3f}"
            f"{row['f1_macro']['mean']:>11.3f}"
            f"{row['roc_auc']['mean']:>11.3f}"
        )

    best_name = max(
        cv_results,
        key=lambda n: (cv_results[n][SELECTION_METRIC]["mean"], cv_results[n]["roc_auc"]["mean"]),
    )
    print(f"\nModel terpilih: {best_name} (F1-macro CV tertinggi)")
    print("Alasan memakai F1-macro: kelas tidak seimbang, sehingga akurasi saja menyesatkan.")

    # --- Latih model terpilih & evaluasi di data uji ------------------------
    best_pipeline = build_pipeline(candidates[best_name]).fit(X_train, y_train)
    proba = best_pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    test_metrics = evaluate(y_test, pred, proba)

    print()
    print("=" * 70)
    print(f"EVALUASI DI DATA UJI (n={len(X_test)}, tidak dipakai saat training)")
    print("=" * 70)
    print(
        classification_report(
            y_test, pred, labels=[0, 1], target_names=LABEL_NAMES, zero_division=0
        )
    )
    print(f"ROC-AUC : {test_metrics['roc_auc']:.3f}")
    matrix = test_metrics["confusion_matrix"]["matrix"]
    print("\nConfusion matrix (baris = aktual, kolom = prediksi):")
    print(f"{'':<22}{'Pred Ditolak':>14}{'Pred Disetujui':>16}")
    print(f"{'Aktual Ditolak':<22}{matrix[0][0]:>14}{matrix[0][1]:>16}")
    print(f"{'Aktual Disetujui':<22}{matrix[1][0]:>14}{matrix[1][1]:>16}")

    # --- Baseline sebagai pembanding ----------------------------------------
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    rule_pred = (X_test["Credit_History"].fillna(1) == 1).astype(int).to_numpy()
    baselines = {
        "Selalu 'Disetujui' (kelas mayoritas)": evaluate(
            y_test, dummy_pred, dummy.predict_proba(X_test)[:, 1]
        ),
        "Aturan: disetujui jika Credit_History = 1": evaluate(
            y_test, rule_pred, rule_pred.astype(float)
        ),
    }
    print("\nPembanding (baseline) di data uji:")
    print(f"{'':<44}{'Akurasi':>9}{'F1-macro':>10}")
    for name, metrics in baselines.items():
        print(f"{name:<44}{metrics['accuracy']:>9.3f}{metrics['f1_macro']:>10.3f}")
    print(
        f"{'Model terpilih: ' + best_name:<44}{test_metrics['accuracy']:>9.3f}{test_metrics['f1_macro']:>10.3f}"
    )

    # --- Simpan model & metrik -------------------------------------------------
    trained_at = datetime.now().astimezone()
    features = top_features(best_pipeline)
    metrics_out = {
        "model_name": best_name,
        "model_version": f"{slugify(best_name)}-{trained_at:%Y%m%d-%H%M}",
        "trained_at": trained_at.isoformat(timespec="seconds"),
        "dataset_file": data_path.name,
        "dataset": summary,
        "features_used": RAW_COLUMNS,
        "excluded_columns": ["Loan_ID", "Gender"],
        "threshold": THRESHOLD,
        "selection_metric": SELECTION_METRIC,
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
        },
        "cv_results": cv_results,
        "test_metrics": test_metrics,
        "baselines": baselines,
        "top_features": features,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics_out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nFitur paling berpengaruh:")
    for item in features[:5]:
        print(f"  - {item['feature']} ({item['label']}): {item['importance']}")
    print(f"\nModel disimpan  : {MODEL_PATH.relative_to(BASE_DIR)}")
    print(f"Metrik disimpan : {METRICS_PATH.relative_to(BASE_DIR)}")
    print(f"Versi model     : {metrics_out['model_version']}")


if __name__ == "__main__":
    main()
