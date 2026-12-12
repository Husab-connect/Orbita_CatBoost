"""Воспроизвести результаты защиты в памяти, не перезаписывая данные и модель."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import RANDOM_STATE, choose_threshold, make_models


def check():
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    template = pd.read_csv(ROOT / "data/sample_submission.csv")
    submission = pd.read_csv(ROOT / "submission.csv")
    bundle = joblib.load(ROOT / "models/best_model.joblib")
    cols = bundle["feature_cols"]
    model, threshold = bundle["model"], bundle["threshold"]
    if not train.id.is_unique or not test.id.is_unique or set(train.id) & set(test.id):
        raise ValueError("Проверьте идентификаторы строк")
    print(f"Обучающие данные: {len(train)}, признаков: {len(cols)}, исход 1: {train.dropout.sum()} ({train.dropout.mean():.1%})")
    print(f"Строк с пропусками: {train.isna().any(axis=1).sum()} в train, {test.isna().any(axis=1).sum()} в test")
    x, xv, y, yv = train_test_split(train[cols], train.dropout, stratify=train.dropout,
                                     test_size=0.20, random_state=RANDOM_STATE)
    results = pd.read_csv(ROOT / "model_comparison.csv")
    models = make_models(x)
    if sorted(results.model) != sorted(models):
        raise ValueError("Состав моделей не совпадает с таблицей сравнения")
    winner = results.sort_values(["macro_f1", "recall_class_1"], ascending=False).iloc[0]
    if winner.model != bundle["model_name"] or not np.isclose(threshold, winner.threshold):
        raise ValueError("Вместе с приложением сохранена другая модель или порог")

    # Отложенные строки не участвуют ни в заполнении пропусков, ни в обучении.
    for row in results.itertuples(index=False):
        refit = models[row.model].fit(x, y)
        probabilities = refit.predict_proba(xv)[:, list(refit.classes_).index(1)]
        macro, recall, cutoff = choose_threshold(yv, probabilities)
        pred = probabilities >= cutoff
        counts = confusion_matrix(yv, pred, labels=[0, 1]).ravel()
        tn, fp, fn, tp = counts
        metrics = [macro, recall, tp / max(tp + fp, 1), (tn + tp) / counts.sum(), cutoff]
        saved = [row.macro_f1, row.recall_class_1, row.precision_class_1, row.accuracy, row.threshold]
        if (not np.allclose(metrics, saved, atol=1e-10, rtol=0)
                or not np.array_equal(counts, [row.tn, row.fp, row.fn, row.tp])):
            raise ValueError(f"{row.model} не совпадает с таблицей сравнения")
        print(f"{row.model}: Macro-F1 {macro:.6f}, порог {cutoff:.0%}, FP {fp}, FN {fn}")
        if row.model == winner.model:
            chosen, scores = cutoff, probabilities

    print(f"{winner.model}, обучение: {len(x)}, валидация: {len(xv)}, порог: {chosen:.0%}")
    print("Порог     TN     FP     FN     TP    Macro-F1")
    for cut in (0.50, 0.60, chosen, 0.70, 0.80):
        pred = scores >= cut
        tn, fp, fn, tp = confusion_matrix(yv, pred, labels=[0, 1]).ravel()
        print(f"{cut:>4.0%} {tn:6} {fp:6} {fn:6} {tp:6}      {f1_score(yv, pred, average='macro'):.6f}")
    # Для прогноза по test используется сохранённая модель после полного обучения.
    probs = model.predict_proba(test[cols])[:, list(model.classes_).index(1)]
    expected = pd.Series((probs >= threshold).astype(int), index=test.id)
    if not submission.id.equals(template.id) or not np.array_equal(submission.dropout, template.id.map(expected)):
        raise ValueError("Проверьте порядок id или прогнозы в submission.csv")
    demo = probs[:25]
    print(f"Пример: {sum(demo >= threshold)} из {len(demo)}, средняя оценка {demo.mean():.1%}, медиана {np.median(demo):.1%}")
    print(f"Совпали все {len(submission)} прогнозов в submission.csv. Класс 1: {submission.dropout.sum()}.")
    print("У test.csv нет меток. Эта сверка подтверждает воспроизводимость, а не качество на тесте.")


if __name__ == "__main__":
    check()
