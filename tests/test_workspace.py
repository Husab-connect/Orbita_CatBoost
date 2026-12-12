"""Regression checks against the local demo data. Run from the project directory."""
import re
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from batch import _predict, _read_csv
from eda import _heatmap_data, _program_summary
from student_fields import CATEGORIES, feature_sections, gpa_to_school_grade, school_grade_to_gpa

ROOT = Path(__file__).resolve().parents[1]


def _analytics():
    from pathlib import Path
    from eda import render_eda
    render_eda(Path("data/train.csv"), Path("model_comparison.csv"))


def _cabinet():
    from student_cabinet import render_tracker, render_stats, render_ai_tutor, render_appeal
    render_tracker()
    render_stats()
    render_ai_tutor()
    render_appeal()


class CabinetTests(unittest.TestCase):
    def test_tracker_task_form(self):
        app = AppTest.from_function(_cabinet, default_timeout=30).run()
        app.button(key="toggle-add-task").click().run()
        submit = next(b.key for b in app.button if b.label == "Сохранить задачу")
        app.button(key=submit).click().run()
        self.assertIn("Введите название задачи.", [w.value for w in app.warning])
        app.text_input(key="tracker_new_title").set_value("Проверить задание")
        app.button(key=submit).click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.session_state["adding_task"])
        self.assertEqual(app.metric[0].value, "1 из 6")
        self.assertEqual(app.session_state["tracker_tasks"][6]["title"], "Проверить задание")

    def test_tracker_and_cohort(self):
        app = AppTest.from_function(_cabinet, default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("plotly_chart")), 2)
        app.checkbox(key="tracker_task_cb_1").check().run()
        self.assertTrue(app.session_state["tracker_tasks"][1]["done"])
        self.assertEqual(app.metric[0].value, "2 из 5")
        app.radio(key="tracker_deadline_filter").set_value("Просроченные").run()
        self.assertFalse(app.exception)
        self.assertIn("В этой категории нет задач.", [x.value for x in app.info])

    def test_tutor_and_appeal(self):
        app = AppTest.from_function(_cabinet, default_timeout=30).run()
        app.button(key="ai_tutor_sample_btn_overfitting").click().run()
        app.button(key="ai_tutor_submit_btn").click().run()
        self.assertEqual(len(app.session_state["ai_tutor_history"]), 1)
        submit = next(b.key for b in app.button if b.label == "Сохранить демо-заявку")
        app.text_area(key="appeal_reason").set_value("Кратко")
        app.button(key=submit).click().run()
        self.assertEqual(len(app.session_state["appeals"]), 0)
        self.assertEqual(app.text_area(key="appeal_reason").value, "Кратко")
        app.text_area(key="appeal_reason").set_value("Прошу проверить оценку за третье задание.")
        app.button(key=submit).click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["appeals"]), 1)


class AnalyticsTests(unittest.TestCase):
    def test_group_totals_and_empty_cells(self):
        full = pd.read_csv(ROOT / "data/train.csv")
        subset = full.query("program == 'Law' and scholarship == 1 and tuition_debt == 1")
        for cohort in (full, subset):
            summary = _program_summary(cohort)
            counts, dropped, rates = _heatmap_data(cohort)
            self.assertEqual(summary.students.sum(), len(cohort))
            self.assertEqual(summary.dropped.sum(), cohort.dropout.sum())
            self.assertEqual(counts.to_numpy().sum(), len(cohort))
            self.assertEqual(dropped.to_numpy().sum(), cohort.dropout.sum())
            self.assertTrue(rates.isna().equals(counts == 0))
            np.testing.assert_allclose((rates * counts).fillna(0), dropped)

    def test_filter_survives_view_changes(self):
        app = AppTest.from_function(_analytics, default_timeout=30).run()
        app.multiselect(key="eda_programs").select("Computer Science").run()
        app.selectbox(key="eda_scholarship").select("Нет").run()
        for name, count in (("Успеваемость", 2), ("Нагрузка и финансы", 3), ("Модели", 1), ("Обзор", 2)):
            app.radio(key="eda_view").set_value(name).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get("plotly_chart")), count)
        self.assertEqual(app.dataframe[0].value["Студентов"].tolist(), [1333])
        self.assertEqual(app.dataframe[0].value["Отчислены"].tolist(), [340])
        app.button(key="eda_reset").click().run()
        self.assertEqual(app.dataframe[0].value["Студентов"].sum(), 9600)


class DiagnosticTests(unittest.TestCase):
    def test_header_and_tabs_have_no_icon_text(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        markup = [part.proto.body for part in app.get("html")]
        banner = next(body for body in markup if '<div class="hero-meta"' in body)
        meta = re.search(r'<div class="hero-meta"[^>]*>(.*?)</div>', banner, re.S).group(1)
        text = " ".join(re.sub(r"<[^>]*>", "", meta).split())
        self.assertEqual(text, "19 показателей 1-й семестр")
        self.assertEqual([tab.label for tab in app.tabs], ["Учёба", "Финансы и нагрузка", "Профиль"])
        styles = next(body for body in markup if "<style>" in body)
        for icon in ("tune", "school"):
            self.assertIn(f"--icon-{icon}:url(", styles)
            self.assertIn(f"var(--icon-{icon})", banner)

    def test_inputs_and_csv_guide_match_model(self):
        features = joblib.load(ROOT / "models/best_model.joblib")["feature_cols"]
        groups = feature_sections(features)
        self.assertCountEqual([key for _, group in groups for key in group], features)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        fields = [w.key for w in (*app.selectbox, *app.number_input)]
        self.assertCountEqual(fields, ["manual_" + key for key in features])
        for scenario, expected in (("low", 0.032), ("medium", 0.647), ("high", 0.911)):
            app.button(key=f"preset_{scenario}_btn").click().run()
            app.button(key="predict").click().run()
            self.assertFalse(app.exception)
            self.assertAlmostEqual(app.session_state["current_risk"], expected, delta=0.001)

    def test_stale_predictions_and_reset(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["current_risk"])
        app.button(key="preset_medium_btn").click().run()
        app.button(key="predict").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(0.4 <= app.session_state["current_risk"] < 0.7)
        app.number_input(key="manual_attendance_pct").set_value(42.4).run()
        self.assertIsNone(app.session_state["current_risk"])
        app.button(key="reset-fields").click().run()
        self.assertIsNone(app.session_state["current_risk"])
        self.assertNotIn("last_prediction", app.session_state)
        self.assertAlmostEqual(app.number_input(key="manual_attendance_pct").value, 80.3)

    def test_school_grade_input_maps_to_model_gpa(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        grade_input = app.number_input(key="manual_high_school_gpa")
        grade_input.set_value(5.0).run()
        self.assertAlmostEqual(app.session_state["draft"]["high_school_gpa"], 4.0)
        app.number_input(key="manual_high_school_gpa").set_value(1.0).run()
        self.assertAlmostEqual(app.session_state["draft"]["high_school_gpa"], 0.0)
        self.assertEqual(school_grade_to_gpa(1.0), 0.0)
        self.assertEqual(gpa_to_school_grade(4.0), 5.0)


class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(ROOT / "models/best_model.joblib")
        cls.features = cls.bundle["feature_cols"]
        cls.data = pd.read_csv(ROOT / "data/test.csv")

    def predict(self, df):
        return _predict(df, self.bundle["model"], self.features, self.bundle["threshold"])

    def test_predictions_match_submission(self):
        result = self.predict(self.data)
        reference = pd.read_csv(ROOT / "submission.csv")
        np.testing.assert_array_equal(result.id, reference.id)
        np.testing.assert_array_equal(result.risk_class, reference.dropout)

    def test_localized_csv_and_reimport(self):
        sample = self.data.head(25).copy()
        expected = self.predict(sample)
        for key, names in CATEGORIES.items():
            sample[key] = sample[key].map(names)
        sample["scholarship"] = sample.scholarship.map({0: "Нет", 1: "Да"})
        for encoding in ("cp1251", "utf-8-sig"):
            payload = sample.to_csv(index=False, decimal=",", sep=";").encode(encoding)
            result = self.predict(_read_csv(payload, self.features))
            np.testing.assert_allclose(result.risk_probability, expected.risk_probability)
            np.testing.assert_allclose(self.predict(result).risk_probability, expected.risk_probability)

    def test_invalid_csv(self):
        with self.assertRaisesRegex(ValueError, "повторяющиеся"):
            _read_csv(b"id,id\n1,2", self.features)
        for key, invalid in (("attendance_pct", 101), ("stress_index", -1),
                             ("program", "?"), ("scholarship", 2), ("sem1_gpa", "x")):
            sample = self.data.head(2).copy()
            sample[key] = sample[key].astype(object)
            sample.loc[1, key] = invalid
            with self.assertRaisesRegex(ValueError, "строке данных 2"):
                self.predict(sample)


if __name__ == "__main__":
    unittest.main()
