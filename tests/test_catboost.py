"""Сравнение моделей, работа с категориями и независимость прогноза студента."""
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from streamlit.testing.v1 import AppTest

from batch import _predict
from train import make_models

ROOT = Path(__file__).resolve().parents[1]


def _analytics():
    from pathlib import Path
    from eda import render_eda
    render_eda(Path("data/train.csv"), Path("model_comparison.csv"))


class ComparisonTests(unittest.TestCase):
    def test_comparison_ranking_and_confusion_counts(self):
        data = pd.read_csv(ROOT / "model_comparison.csv")
        self.assertCountEqual(data.model, ["LogisticRegression", "CatBoost", "RandomForest", "MLP_neural_network"])
        self.assertTrue(data.macro_f1.is_monotonic_decreasing)
        self.assertEqual(data.iloc[0].model, joblib.load(ROOT / "models/best_model.joblib")["model_name"])
        for r in data.itertuples():
            self.assertEqual(r.tp + r.fn, 422)
            self.assertEqual(r.tn + r.fp, 1498)
            self.assertAlmostEqual(r.tp / (r.tp + r.fp), r.precision_class_1)
            self.assertAlmostEqual(r.tp / (r.tp + r.fn), r.recall_class_1)
            self.assertAlmostEqual((r.tp + r.tn) / 1920, r.accuracy)
            self.assertAlmostEqual(r.tp / (2*r.tp + r.fp + r.fn) + r.tn / (2*r.tn + r.fp + r.fn), r.macro_f1)

    def test_catboost_native_categories_and_missing_inputs(self):
        data = pd.read_csv(ROOT / "data/test.csv", nrows=4)
        bundle = joblib.load(ROOT / "models/comparison_model.joblib")
        self.assertEqual(bundle["model_name"], "CatBoost")
        model, cols = bundle["model"], bundle["feature_cols"]
        self.assertNotIn("id", cols)
        self.assertNotIn("dropout", cols)
        self.assertEqual(len(cols), 19)
        self.assertIsInstance(make_models(data[cols])["CatBoost"].named_steps["model"], CatBoostClassifier)
        cb = model.named_steps["model"]
        self.assertEqual([cb.feature_names_[i] for i in cb.get_cat_feature_indices()], ["gender", "program"])
        data.loc[0, ["gender", "sem1_gpa", "program"]] = np.nan
        out = _predict(data, model, cols, bundle["threshold"])
        self.assertTrue(out.risk_probability.between(0, 1).all())
        np.testing.assert_array_equal(out.risk_class, out.risk_probability >= bundle["threshold"])

    def test_personal_comparison_does_not_change_profile(self):
        a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        a.button(key="preset_medium_btn").click().run()
        a.button(key="predict").click().run()
        state = a.session_state
        score, count = state["current_risk"], len(state["notifications"])
        a.toggle(key="compare_student_models").set_value(True).run()
        self.assertFalse(a.exception)
        self.assertEqual(dict((m.label, m.value) for m in a.metric),
                         {"Logistic Regression": "64,7%", "CatBoost": "61,1%"})
        self.assertEqual(a.session_state["current_risk"], score)
        self.assertEqual(len(a.session_state["notifications"]), count)
        a.number_input(key="manual_attendance_pct").set_value(42.4).run()
        self.assertFalse(a.metric)
        self.assertIsNone(a.session_state["current_risk"])

    def test_analytics_includes_all_four_models(self):
        a = AppTest.from_function(_analytics, default_timeout=60).run()
        a.radio(key="eda_view").set_value("Модели").run()
        self.assertFalse(a.exception)
        self.assertEqual(len(a.get("plotly_chart")), 1)
        self.assertEqual(len(a.dataframe), 2)
        for t in a.dataframe:
            self.assertEqual(len(t.value), 4)
            self.assertEqual(t.value["Модель"].tolist(),
                             ["Logistic Regression", "CatBoost", "Random Forest", "MLP"])


if __name__ == "__main__":
    unittest.main()
