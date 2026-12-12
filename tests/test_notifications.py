"""Проверки ТЗ для центра уведомлений и четырёх модулей кабинета."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def _history():
    import streamlit as st
    from notifications import add_notification, init_notification_state, render_notification_center
    init_notification_state()
    if "loaded_history" not in st.session_state:
        for i in range(1, 13):
            add_notification("yellow", f"Событие {i}", "Проверка")
        st.session_state.loaded_history = True
    render_notification_center(current_risk=0.65, student_name="Иван И.")


def _settings():
    import streamlit as st
    from notifications import init_notification_state, render_sidebar_settings, render_notification_center
    tab1, tab2, tab3, tab4 = st.tabs(["Проверка", "CSV", "Аналитика", "Личный кабинет"])
    with tab4:
        init_notification_state()
        render_sidebar_settings()
        render_notification_center(current_risk=0.65, student_name="Иван И.")


def _cabinet():
    from student_cabinet import render_tracker, render_stats, render_ai_tutor, render_appeal
    for func in (render_tracker, render_stats, render_ai_tutor, render_appeal):
        func()


class NotificationTests(unittest.TestCase):
    def checked(self, app):
        app.run()
        self.assertFalse(app.exception, [e.message for e in app.exception])
        return app

    def test_exact_toast_text_icons_history_and_boundaries(self):
        for risk, zone, icon, text in [
            (0, "green", "🟢", "Вы в безопасности. Так держать!"),
            (.3999, "green", "🟢", "Вы в безопасности. Так держать!"),
            (.4, "yellow", "🟡", "Жёлтая зона. Обратите внимание на посещаемость."),
            (.65, "yellow", "🟡", "Жёлтая зона. Обратите внимание на посещаемость."),
            (.6999, "yellow", "🟡", "Жёлтая зона. Обратите внимание на посещаемость."),
            (.7, "red", "🔴", "ВНИМАНИЕ! Красная зона. Свяжитесь с куратором!"),
            (1, "red", "🔴", "ВНИМАНИЕ! Красная зона. Свяжитесь с куратором!"),
        ]:
            with self.subTest(risk=risk):
                app = self.checked(AppTest.from_string(
                    f"from notifications import check_risk_alert\ncheck_risk_alert({risk}, 'Иван И.')"))
                events = app.session_state["notifications"]
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0]["zone"], zone)
                self.assertIn("Иван И.", events[0]["text"])
                self.assertEqual([(t.proto.icon, t.proto.body) for t in app.get("toast")], [(icon, text)])

    def test_center_banners_and_manual_check(self):
        for risk, banner in [(0.15, "success"), (.4, "warning"), (.7, "error")]:
            with self.subTest(risk=risk):
                app = self.checked(AppTest.from_string(
                    f"from notifications import render_notification_center\nrender_notification_center({risk}, 'Иван И.')"))
                self.assertEqual(len(app.get(banner)), 1)
                self.assertEqual(app.metric[0].value, "0")
                self.assertEqual(app.button(key="check_my_risk_btn").label, "🔄 Проверить мой риск")
                app.button(key="check_my_risk_btn").click().run()
                self.assertEqual(app.metric[0].value, "1")
                self.assertEqual(len(app.get("toast")), 1)

    def test_history_newest_ten_read_and_clear(self):
        app = self.checked(AppTest.from_function(_history))
        self.assertIn("📜 История уведомлений", [x.label for x in app.expander])
        self.assertEqual(app.metric[0].value, "12")
        self.assertEqual([x.key for x in app.button if x.label == "Прочитано"],
                         [f"mark_read_{i}" for i in range(12, 2, -1)])
        app.button(key="mark_read_12").click().run()
        self.assertTrue(app.session_state["notifications"][-1]["read"])
        self.assertEqual(app.metric[0].value, "11")
        app.button(key="mark_all_notifications_read").click().run()
        self.assertEqual(app.metric[0].value, "0")
        app.button(key="clear_all_notifications").click().run()
        self.assertEqual(app.session_state["notifications"], [])

    def test_sidebar_example_and_changed_thresholds(self):
        app = self.checked(AppTest.from_function(_settings))
        self.assertEqual(app.sidebar.toggle[0].label, "🔔 Push-уведомления")
        self.assertTrue(app.sidebar.toggle[0].value)
        sliders = {s.label: (s.min, s.max, s.value) for s in app.sidebar.slider}
        self.assertEqual(sliders["Порог красной зоны"], (.5, .9, .7))
        self.assertEqual(sliders["Порог жёлтой зоны"], (.2, .6, .4))
        self.assertCountEqual(app.sidebar.multiselect[0].value, ["Изменение зоны риска",
                              "Новые рекомендации", "Просроченные задачи", "Приближение дедлайна"])
        app.slider(key="setting_red_threshold").set_value(.6).run()
        self.assertEqual(len(app.error), 1)
        self.assertEqual(app.metric[0].value, "1")
        app.toggle[0].set_value(False).run()
        app.button(key="check_my_risk_btn").click().run()
        self.assertEqual(app.metric[0].value, "2")
        self.assertFalse(app.get("toast"))

    def test_deadlines_including_startup_and_repeat(self):
        app = self.checked(AppTest.from_file(str(ROOT / "app.py"), default_timeout=45))
        expected = ["Просроченные задачи", "Приближение дедлайна"]
        self.assertEqual([n["title"] for n in app.session_state["notifications"]], expected)
        self.assertEqual([s.proto.body.split(":")[0] for s in app.get("toast")], expected)
        app.run()
        self.assertFalse(app.get("toast"))
        self.assertEqual(len(app.session_state["notifications"]), 2)

    def test_deadline_cutoff_and_completed(self):
        app = self.checked(AppTest.from_string("""
from datetime import date, timedelta
from notifications import notify_tracker_deadlines
tasks = [dict(id=d, title=str(d), deadline=date.today()+timedelta(days=d), done=d==-2)
         for d in (-2,-1,0,1,2)]
notify_tracker_deadlines(tasks)
notify_tracker_deadlines(tasks)
"""))
        self.assertEqual([n["title"] for n in app.session_state["notifications"]],
                         ["Просроченные задачи", "Приближение дедлайна", "Приближение дедлайна"])
        self.assertEqual(len(app.get("toast")), 3)

    def test_zone_score_percentile_cutoffs_and_event_filters(self):
        app = self.checked(AppTest.from_string("""
from notifications import *
import streamlit as st
init_notification_state()
for r in [.1, .2, .4, .55, .7, .85]:
    notify_risk_zone_change(r, "Иван И.")
for p in [30, 29, 28, 31, 29]:
    notify_stats_percentile(p)
for value in [50, 49]:
    notify_ai_tutor_score(value)
st.session_state.enabled_events = []
notify_risk_zone_change(.1, "Иван И.")
notify_ai_tutor_score(0)
notify_stats_percentile(55)
notify_stats_percentile(0)
"""))
        self.assertEqual([n["title"] for n in app.session_state["notifications"]],
                         ["Изменение зоны риска"] * 2 + ["Новые рекомендации"] * 3)
        self.assertEqual(len(app.get("toast")), 5)

    def test_tracker_and_tutor_feedback(self):
        app = self.checked(AppTest.from_function(_cabinet, default_timeout=45))
        self.assertTrue(any("Просрочено" in x.value for x in app.error))
        self.assertTrue(any("завтра" in x.value for x in app.warning))
        app.text_area(key="input_ai_tutor_answer_overfitting").set_value("пока не знаю").run()
        app.button(key="ai_tutor_submit_btn").click().run()
        self.assertEqual(app.metric[-1].value, "0 / 100")
        self.assertTrue(app.info)
        self.assertEqual(app.session_state["notifications"][-1]["title"], "Новые рекомендации")

    def test_comparison_uses_100_profiles_and_sends_a_recommendation(self):
        app = self.checked(AppTest.from_function(_cabinet, default_timeout=45))
        self.assertEqual(len(app.session_state["cohort_data"]), 100)
        self.assertEqual(len(app.get("plotly_chart")), 2)
        app.slider(key="input_student_avg_grade").set_value(2.0)
        app.slider(key="input_student_completed_tasks").set_value(0).run()
        self.assertEqual(app.session_state["notifications"][-1]["title"], "Новые рекомендации")
        self.assertIn("перцентил", app.session_state["notifications"][-1]["text"])


if __name__ == "__main__":
    unittest.main()
