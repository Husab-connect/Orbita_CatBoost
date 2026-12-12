"""Запуск примера из корня проекта: python -m streamlit run example_tab4.py.

Для вставки в приложение с готовой четвёртой вкладкой оставьте импорты
и блок with tab4. Вызовите настройки и центр один раз на странице.
"""
import streamlit as st

from notifications import (
    init_notification_state,
    render_notification_center,
    render_sidebar_settings,
)
from student_cabinet import render_appeal, render_ai_tutor, render_stats, render_tracker
from theme import apply_theme

# Только для запуска примера отдельным приложением.
st.set_page_config(page_title="Личный кабинет студента", layout="wide")
apply_theme()
tab4 = st.tabs(["Личный кабинет студента"])[0]

# Начало блока для вставки. Можно передать расчёт своей модели вместо 0.65.
with tab4:
    init_notification_state()
    render_sidebar_settings()

    tracker, stats, tutor, appeals = st.tabs(["Трекер", "Поток", "ИИ-тренажёр", "Апелляции"])
    with tracker:
        render_tracker()
    with stats:
        render_stats()
    with tutor:
        render_ai_tutor()
    with appeals:
        render_appeal()

    st.divider()
    render_notification_center(current_risk=0.65, student_name="Иван И.")
