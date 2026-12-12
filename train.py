from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from catboost import CatBoostClassifier
from sklearn.base import clone

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (f1_score, recall_score, precision_score,
                             accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RANDOM_STATE = 42
TARGET = "dropout"


def make_preprocessor(X: pd.DataFrame):
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, num_cols),
                              ("cat", categorical, cat_cols)]), cat_cols, num_cols


def make_catboost_pipeline(cat_cols, num_cols):
    # Keep category names and strings intact for CatBoost. Fit imputers on training rows only.
    inputs = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), num_cols),
        ("categories", SimpleImputer(strategy="most_frequent"), cat_cols),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    classifier = CatBoostClassifier(
        cat_features=cat_cols, loss_function="Logloss", auto_class_weights="Balanced",
        iterations=400, depth=6, learning_rate=0.05, random_seed=RANDOM_STATE,
        thread_count=4, verbose=False, allow_writing_files=False,
    )
    return Pipeline([("preprocess", inputs), ("model", classifier)])


def make_models(X):
    preprocessor, cat_cols, num_cols = make_preprocessor(X)
    return {
        "LogisticRegression": ImbPipeline([
            ("preprocess", clone(preprocessor)),
            ("balance", RandomOverSampler(random_state=RANDOM_STATE)),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced",
                                         C=0.7, random_state=RANDOM_STATE))]),
        "RandomForest": ImbPipeline([
            ("preprocess", clone(preprocessor)),
            ("model", RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                    class_weight="balanced_subsample", max_features="sqrt",
                    random_state=RANDOM_STATE, n_jobs=-1))]),
        "MLP_neural_network": ImbPipeline([
            ("preprocess", clone(preprocessor)),
            ("balance", RandomOverSampler(random_state=RANDOM_STATE)),
            ("model", MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                    solver="adam", alpha=0.001, batch_size=64, learning_rate_init=0.001,
                    max_iter=350, early_stopping=True, validation_fraction=0.15,
                    n_iter_no_change=25, random_state=RANDOM_STATE))]),
        "CatBoost": make_catboost_pipeline(cat_cols, num_cols),
    }


def choose_threshold(y_true, probabilities):
    thresholds = np.arange(0.20, 0.801, 0.01)
    rows = []
    for threshold in thresholds:
        pred = (probabilities >= threshold).astype(int)
        rows.append((f1_score(y_true, pred, average="macro", zero_division=0),
                     recall_score(y_true, pred, zero_division=0), threshold))
    # Macro-F1 is the competition metric; recall breaks exact ties.
    return max(rows, key=lambda x: (x[0], x[1]))


def main():
    train_path = DATA / "train.csv"
    test_path = DATA / "test.csv"
    sample_path = DATA / "sample_submission.csv"
    for p in (train_path, test_path, sample_path):
        if not p.exists():
            raise FileNotFoundError(f"Не найден файл: {p}")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    sample = pd.read_csv(sample_path)
    if TARGET not in train:
        raise ValueError("В train.csv отсутствует столбец dropout")

    y = train[TARGET].astype(int)
    feature_cols = [c for c in train.columns if c not in [TARGET, "id"]]
    missing = set(feature_cols) - set(test.columns)
    if missing:
        raise ValueError(f"В test.csv отсутствуют признаки: {sorted(missing)}")
    X = train[feature_cols].copy()
    X_test = test[feature_cols].copy()

    print("Размер train:", train.shape, "| test:", test.shape)
    print("Распределение классов:\n", y.value_counts(normalize=True).sort_index())
    print("Пропуски в train:\n", X.isna().sum()[X.isna().sum() > 0])

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    models = make_models(X_tr)
    MODELS.mkdir(exist_ok=True)

    results = []
    for name, pipeline in models.items():
        print(f"\n=== Обучение {name} ===")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(X_tr, y_tr)
        probs = pipeline.predict_proba(X_val)[:, 1]
        macro, recall, threshold = choose_threshold(y_val, probs)
        pred = (probs >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        metrics = {
            "model": name,
            "macro_f1": float(macro),
            "recall_class_1": float(recall_score(y_val, pred, zero_division=0)),
            "precision_class_1": float(precision_score(y_val, pred, zero_division=0)),
            "accuracy": float(accuracy_score(y_val, pred)),
            "threshold": float(threshold),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        }
        results.append(metrics)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print("Матрица ошибок [[TN, FP], [FN, TP]]:\n", confusion_matrix(y_val, pred))
        print(classification_report(y_val, pred, digits=3, zero_division=0))

    results = sorted(results, key=lambda r: (r["macro_f1"], r["recall_class_1"]), reverse=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv(ROOT / "model_comparison.csv", index=False)
    print("\nСравнение моделей:\n", results_df.to_string(index=False))

    winner = results[0]
    best_name = winner["model"]
    best_threshold = winner["threshold"]
    print(f"\nЛучшая модель на валидации: {best_name}; threshold={best_threshold:.2f}")

    # Only the winner drives the official submission. The second bundle is for side-by-side scores.
    final_models = make_models(X)

    def refit_bundle(result):
        name = result["model"]
        fitted = final_models[name].fit(X, y)
        return {"model": fitted, "threshold": result["threshold"], "model_name": name,
                "feature_cols": feature_cols, "validation_metrics": result}

    comparison_name = "CatBoost" if best_name != "CatBoost" else "LogisticRegression"
    comparison = next(row for row in results if row["model"] == comparison_name)
    bundle = refit_bundle(winner)
    alternative = refit_bundle(comparison)
    joblib.dump(bundle, MODELS / "best_model.joblib")
    joblib.dump(alternative, MODELS / "comparison_model.joblib", compress=3)
    best_model = bundle["model"]

    test_probs = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_probs >= best_threshold).astype(int)
    submission = sample[["id"]].copy()
    pred_map = pd.Series(test_pred, index=test["id"]).to_dict()
    submission[TARGET] = submission["id"].map(pred_map).astype(int)
    if submission[TARGET].isna().any():
        raise ValueError("Не удалось сопоставить все id из sample_submission.csv")
    submission.to_csv(ROOT / "submission.csv", index=False, encoding="utf-8")
    print("\nГотово: submission.csv")
    print("Распределение прогнозов:\n", submission[TARGET].value_counts())
    print("Проверь, что в файле ровно две колонки: id,dropout")

if __name__ == "__main__":
    main()
