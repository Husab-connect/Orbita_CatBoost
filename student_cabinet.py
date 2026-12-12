from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from html import escape
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from notifications import (
    notify_ai_tutor_score,
    notify_stats_percentile,
    notify_tracker_deadlines,
)
from theme import COLORS, metric_grid, style_plot, symbol

EXAM_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "overfitting": {
        "title": "Переобучение модели (Overfitting)",
        "question": "Объясните, что такое переобучение модели и как с ним бороться.",
        "sample_answer": (
            "Переобучение возникает, когда модель слишком точно запоминает шум и частные детали "
            "обучающей выборки, из-за чего падает её обобщающая способность на тестовых и валидационных данных. "
            "Для борьбы используют L1/L2-регуляризацию, Dropout, раннюю остановку (early stopping), "
            "кросс-валидацию и расширение обучающей выборки."
        ),
        "hint": (
            "Упомяните поведение на обучающей и тестовой выборках, запоминание шума, "
            "обобщающую способность и способы борьбы (регуляризация, кросс-валидация, "
            "увеличение данных, упрощение модели, early stopping)."
        ),
        "criteria": [
            (
                "Высокое качество на обучении",
                ("обучающ", "тренировоч", "train", "исходных данных"),
                "Уточните, что переобученная модель показывает очень высокое качество именно на обучающей выборке.",
            ),
            (
                "Падение качества на новых данных",
                ("тестов", "валидац", "новых данн", "обобщ", "test", "val", "ошибается на новых"),
                "Добавьте, что на новых (тестовых/валидационных) данных качество резко падает — страдает обобщающая способность.",
            ),
            (
                "Запоминание шума и частностей",
                ("шум", "запомин", "подгоня", "подстраив", "выброс", "случайн"),
                "Объясните причину: модель запоминает шум и случайные особенности вместо общих закономерностей.",
            ),
            (
                "Методы регуляризации / ограничения сложности",
                ("регуляриз", "l1", "l2", "dropout", "упрост", "глубин", "early stopping", "ранн"),
                "Назовите способы борьбы со сложностью модели: L1/L2-регуляризация, Dropout, ограничение глубины деревьев или ранняя остановка.",
            ),
            (
                "Данные и валидация",
                ("кросс-валид", "cross-val", "больше данн", "аугмент", "увелич", "выборк"),
                "Укажите работу с данными и проверкой: кросс-валидация, увеличение объёма данных или аугментация.",
            ),
        ],
    },
    "metrics": {
        "title": "Метрики классификации: Precision, Recall, F1",
        "question": "В чём разница между Precision, Recall и F1-score и почему Accuracy бывает обманчивой?",
        "sample_answer": (
            "Precision показывает точность положительных прогнозов (долю истинно положительных среди всех предсказанных), "
            "а Recall — полноту обнаружения всех реальных положительных случаев. F1-score объединяет их через "
            "гармоническое среднее. Accuracy обманчива при сильном дисбалансе классов, когда редкий класс почти не предсказывается."
        ),
        "hint": (
            "Раскройте дисбаланс классов, долю верных среди предсказанных положительных (Precision), "
            "долю найденных среди всех реальных положительных (Recall) и гармоническое среднее (F1)."
        ),
        "criteria": [
            (
                "Precision (Точность)",
                ("precision", "точност", "предсказанн", "ложноположит", "fp"),
                "Опишите Precision: какая доля объектов, отнесённых моделью к положительному классу, действительно положительна.",
            ),
            (
                "Recall (Полнота)",
                ("recall", "полнот", "найденн", "пропуск", "ложноотрицат", "fn"),
                "Опишите Recall: какую долю всех реальных положительных объектов модель смогла обнаружить.",
            ),
            (
                "F1-score",
                ("f1", "гармонич", "баланс", "средн"),
                "Укажите, что F1-score — это гармоническое среднее Precision и Recall, балансирующее обе метрики.",
            ),
            (
                "Проблема дисбаланса классов",
                ("дисбаланс", "несбаланс", "редк", "accuracy", "доля правильн"),
                "Поясните, почему Accuracy обманчива при дисбалансе классов (когда редкий класс почти не предсказывается).",
            ),
        ],
    },
    "boosting": {
        "title": "Градиентный бустинг и CatBoost",
        "question": "Как работает градиентный бустинг (например, CatBoost) и чем он отличается от Random Forest?",
        "sample_answer": (
            "В градиентном бустинге деревья обучаются последовательно: каждое новое дерево исправляет ошибки "
            "(антиградиент функции потерь) предыдущего ансамбля. В Random Forest деревья обучаются "
            "независимо друг от друга (бэггинг). CatBoost умеет работать "
            "с категориальными признаками и использует симметричные деревья."
        ),
        "hint": (
            "Сравните последовательное и параллельное обучение деревьев, исправление ошибок "
            "(остатков/градиентов), работу с категориальными признаками."
        ),
        "criteria": [
            (
                "Последовательное обучение",
                ("последоват", "по очеред", "шаг за шагом", "каждое следующ"),
                "Укажите, что в бустинге деревья строятся последовательно, а не независимо.",
            ),
            (
                "Исправление ошибок / градиенты",
                ("ошибк", "остатк", "градиент", "функци потерь", "loss"),
                "Поясните, что каждое новое дерево обучается исправлять ошибки (антиградиент функции потерь) предыдущего ансамбля.",
            ),
            (
                "Отличие от Random Forest",
                ("случайн", "лес", "random forest", "параллел", "независим", "бэггинг", "bagging"),
                "Уточните, что в Random Forest деревья обучаются независимо, а их прогнозы усредняются.",
            ),
            (
                "Особенности CatBoost",
                ("категориал", "симметрич", "oblivious", "catboost", "кодирован"),
                "Добавьте особенность CatBoost: встроенная работа с категориальными признаками без ручного One-Hot и симметричные деревья.",
            ),
        ],
    },
}

XP_PER_TASK = 25
XP_PER_LEVEL = 50

APPEAL_SUBJECTS: List[str] = [
    "Программирование на Python",
    "Машинное обучение",
    "История",
    "Базы данных",
    "Математический анализ",
    "Алгоритмы и структуры данных",
]


def _default_tasks() -> Dict[int, Dict[str, Any]]:
    today = date.today()
    return {
        1: {
            "id": 1,
            "title": "Сдать практику по Python",
            "deadline": today - timedelta(days=1),
            "done": False,
        },
        2: {
            "id": 2,
            "title": "Написать конспект по истории",
            "deadline": today + timedelta(days=1),
            "done": False,
        },
        3: {
            "id": 3,
            "title": "Подготовить лабораторную по базам данных",
            "deadline": today + timedelta(days=3),
            "done": False,
        },
        4: {
            "id": 4,
            "title": "Пройти тест по машинному обучению",
            "deadline": today + timedelta(days=7),
            "done": False,
        },
        5: {
            "id": 5,
            "title": "Оформить отчёт по проектной работе",
            "deadline": today + timedelta(days=10),
            "done": True,
        },
    }


def _generate_cohort_data(n_students: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    grades = np.clip(rng.normal(loc=3.9, scale=0.55, size=n_students), 2.0, 5.0)
    grades = np.round(grades, 2)
    raw_tasks = (grades - 2.0) * 4.5 + rng.normal(loc=4.0, scale=2.6, size=n_students)
    tasks = np.clip(np.rint(raw_tasks), 0, 20).astype(int)
    return pd.DataFrame(
        {
            "student_id": [f"ST-{i:03d}" for i in range(1, n_students + 1)],
            "avg_grade": grades,
            "completed_tasks": tasks,
        }
    )


def init_cabinet_state() -> None:
    """Инициализирует состояние всех модулей личного кабинета в st.session_state."""
    if "tracker_tasks" not in st.session_state:
        st.session_state.tracker_tasks = _default_tasks()
    if "tracker_next_id" not in st.session_state:
        st.session_state.tracker_next_id = max(st.session_state.tracker_tasks, default=0) + 1
    if "cohort_data" not in st.session_state:
        st.session_state.cohort_data = _generate_cohort_data(100)
    if "student_avg_grade" not in st.session_state:
        st.session_state.student_avg_grade = 4.1
    if "student_completed_tasks" not in st.session_state:
        st.session_state.student_completed_tasks = 12
    if "ai_tutor_last_result" not in st.session_state:
        st.session_state.ai_tutor_last_result = None
    if "ai_tutor_history" not in st.session_state:
        st.session_state.ai_tutor_history = []
    if "appeals" not in st.session_state:
        st.session_state.appeals = []


def _set_task_done(task_id: int) -> None:
    state = st.session_state
    state.tracker_tasks[task_id]["done"] = state[f"tracker_task_cb_{task_id}"]


def _toggle_tracker_form():
    st.session_state.adding_task = not st.session_state.get("adding_task", False)


def _add_tracker_task() -> None:
    state = st.session_state
    title = state.tracker_new_title.strip()
    if not title:
        state.tracker_form_notice = (False, "Введите название задачи.")
        return
    if state.tracker_new_deadline is None:
        state.tracker_form_notice = (False, "Выберите срок сдачи.")
        return

    task_id = state.tracker_next_id
    state.tracker_tasks[task_id] = {
        "id": task_id,
        "title": title,
        "deadline": state.tracker_new_deadline,
        "done": False,
    }
    state.tracker_next_id += 1
    state.tracker_new_title = ""
    state.tracker_new_deadline = date.today() + timedelta(days=1)
    state.adding_task = False
    state.tracker_form_notice = (True, "Задача добавлена в трекер.")


def render_tracker() -> None:
    init_cabinet_state()
    tasks: Dict[int, Dict[str, Any]] = st.session_state.tracker_tasks
    today = date.today()
    tomorrow = today + timedelta(days=1)
    notify_tracker_deadlines(tasks.values())

    active = sorted(
        (task for task in tasks.values() if not task["done"]),
        key=lambda task: (task["deadline"], task["id"]),
    )
    completed = sorted(
        (task for task in tasks.values() if task["done"]),
        key=lambda task: (task["deadline"], task["id"]),
    )
    overdue = [task for task in active if task["deadline"] < today]
    due_soon = [task for task in active if today <= task["deadline"] <= tomorrow]
    progress = len(completed) / len(tasks) if tasks else 0.0
    xp = len(completed) * XP_PER_TASK
    level = 1 + xp // XP_PER_LEVEL
    xp_to_next = XP_PER_LEVEL - xp % XP_PER_LEVEL

    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute",
                      key="tracker-header"):
        st.html(f'<h3 class="panel-title">{symbol("fact_check")} <span>Академический трекер</span></h3>', width="content")
        st.button("Добавить задачу" if not st.session_state.get("adding_task") else "Отмена",
                  icon=":material/add:" if not st.session_state.get("adding_task") else ":material/close:",
                  key="toggle-add-task", on_click=_toggle_tracker_form)
    notice = st.session_state.pop("tracker_form_notice", None)
    if notice and notice[0]:
        st.info(notice[1])
    if st.session_state.get("adding_task"):
        with st.form("add_tracker_task_form"):
            title_col, date_col = st.columns([3, 2])
            title_col.text_input(
                "Название задачи",
                placeholder="Например, решить домашнее задание по статистике",
                key="tracker_new_title",
            )
            date_col.date_input(
                "Срок сдачи",
                value=today + timedelta(days=1),
                key="tracker_new_deadline",
            )
            st.form_submit_button("Сохранить задачу", type="primary", on_click=_add_tracker_task)
            if notice and not notice[0]:
                st.warning(notice[1])
    with st.container(key="panel-tracker-summary", border=True):
        done_col, overdue_col, soon_col, xp_col = st.columns(4)
        done_col.metric("Выполнено", f"{len(completed)} из {len(tasks)}")
        overdue_col.metric("Просрочено", len(overdue))
        soon_col.metric("Сегодня и завтра", len(due_soon))
        xp_col.metric(f"Опыт · уровень {level}", f"{xp} XP")
        st.progress(progress, text=f"Прогресс по всем задачам · {progress:.0%}")
        st.caption(f"{XP_PER_TASK} XP за каждую отмеченную задачу. До следующего уровня {xp_to_next} XP.")

    filters = {
        "Все": active + completed,
        "К выполнению": active,
        "Просроченные": overdue,
        "Сегодня и завтра": due_soon,
        "Выполненные": completed,
    }
    selected = st.radio(
        "Фильтр задач", list(filters), horizontal=True, key="tracker_deadline_filter", label_visibility="collapsed"
    )

    with st.container(key="panel-tracker-tasks", border=True):
        if not filters[selected]:
            st.info("Нажмите «Добавить задачу», чтобы начать." if not tasks else "В этой категории нет задач.")

        for task in filters[selected]:
            task_id = task["id"]
            deadline = task["deadline"]
            days_left = (deadline - today).days

            col_check, col_status = st.columns([3, 2], vertical_alignment="center")
            with col_check:
                label = re.sub(r"([\\`*_{}\[\]<>()#+.!|~:$-])", r"\\\1", task["title"])
                st.checkbox(
                    label,
                    value=task["done"],
                    key=f"tracker_task_cb_{task_id}",
                    on_change=_set_task_done,
                    args=(task_id,),
                )
                st.caption(f"Срок сдачи · {deadline:%d.%m.%Y}")

            with col_status:
                if task["done"]:
                    tone, status = "calm", "Выполнено"
                elif days_left < 0:
                    tone, status = "urgent", f"Просрочено на {-days_left} дн."
                elif days_left == 0:
                    tone, status = "urgent", "Сдать сегодня"
                elif days_left == 1:
                    tone, status = "watch", "Сдать завтра"
                else:
                    tone, status = "calm", f"До сдачи {days_left} дн."
                if tone == "urgent":
                    st.error(status)
                elif tone == "watch":
                    st.warning(status)
                else:
                    st.html(f'<div class="task-status"><span class="status {tone}">{status}</span></div>')


def save_cabinet_value(key):
    st.session_state[key] = st.session_state[f"input_{key}"]


def cabinet_input(key):
    widget = f"input_{key}"
    st.session_state.setdefault(widget, st.session_state[key])
    return {"key": widget, "on_change": save_cabinet_value, "args": (key,)}


def render_stats() -> None:
    """Модуль 2: Сравнение показателей студента с потоком из 100 студентов."""
    init_cabinet_state()
    cohort: pd.DataFrame = st.session_state.cohort_data

    st.subheader("Сравнение с потоком")
    st.caption(
        f"Демо-выборка из {len(cohort)} студентов. Укажите средний балл "
        "и число закрытых задач за семестр."
    )

    with st.container(key="panel-cohort-inputs", border=True):
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            my_grade = st.slider(
                "Ваш средний балл (по 5-балльной шкале)",
                min_value=2.0,
                max_value=5.0,
                step=0.1,
                **cabinet_input("student_avg_grade"),
            )
        with col_s2:
            my_tasks = st.slider(
                "Количество закрытых задач за семестр",
                min_value=0,
                max_value=20,
                step=1,
                **cabinet_input("student_completed_tasks"),
            )

    grade_percentile = float((cohort["avg_grade"] <= my_grade).mean() * 100)
    tasks_percentile = float((cohort["completed_tasks"] <= my_tasks).mean() * 100)
    composite_cohort = (cohort["avg_grade"] / 5.0) * 0.6 + (cohort["completed_tasks"] / 20.0) * 0.4
    my_composite = (my_grade / 5.0) * 0.6 + (my_tasks / 20.0) * 0.4
    overall_percentile = float((composite_cohort <= my_composite).mean() * 100)

    # Точечная интеграция с модулем push-уведомлений (< 30-го перцентиля → Новые рекомендации)
    notify_stats_percentile(overall_percentile)

    avg_cohort_grade = float(cohort["avg_grade"].mean())
    avg_cohort_tasks = float(cohort["completed_tasks"].mean())

    metric_grid([
        ("school", "Ваш средний балл", f"{my_grade:.1f}".replace(".", ","),
         f"{my_grade - avg_cohort_grade:+.2f} к среднему".replace(".", ",")),
        ("task_alt", "Закрытые задачи", str(my_tasks),
         f"{my_tasks - avg_cohort_tasks:+.1f} к среднему".replace(".", ",")),
        ("query_stats", "Перцентиль", f"{overall_percentile:.0f}", "По двум показателям"),
    ])

    st.caption(
        f"У {overall_percentile:.0f}% студентов итоговый показатель равен вашему или ниже. "
        "В расчёте средний балл даёт 60%, количество закрытых задач — 40%. "
        "Оба значения выражены в долях от максимума."
    )

    chart_col1, chart_col2 = st.columns(2)
    chart_config = {"displayModeBar": False, "scrollZoom": False}
    legend = dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5, font_size=11)

    with chart_col1:
        with st.container(key="panel-cohort-grades", border=True):
            fig_hist = px.histogram(
                cohort,
                x="avg_grade",
                nbins=15,
                labels={"avg_grade": "Средний балл", "count": "Студенты"},
                color_discrete_sequence=[COLORS["violet"]],
            )
            fig_hist.update_traces(
                opacity=0.82, marker_line_color="rgba(255,255,255,0.7)", marker_line_width=1,
                hovertemplate="Балл %{x}<br>Студентов %{y}<extra></extra>", showlegend=False,
            )
            fig_hist.add_vline(
                x=my_grade,
                line_width=3,
                line_dash="dash",
                line_color=COLORS["coral"],
                showlegend=True, name=f"Вы · {my_grade:.1f}".replace(".", ","),
            )
            fig_hist.add_vline(
                x=avg_cohort_grade,
                line_width=2,
                line_dash="dot",
                line_color=COLORS["indigo"],
                showlegend=True, name=f"Среднее · {avg_cohort_grade:.2f}".replace(".", ","),
            )
            style_plot(fig_hist, title="Средний балл в потоке", height=345, bottom_margin=70)
            fig_hist.update_layout(yaxis_title="Число студентов", legend=legend, separators=", ")
            fig_hist.update_xaxes(range=[1.9, 5.1], fixedrange=True)
            fig_hist.update_yaxes(fixedrange=True)
            st.plotly_chart(fig_hist, theme=None, config=chart_config)

    with chart_col2:
        with st.container(key="panel-cohort-position", border=True):
            fig_scatter = go.Figure()
            fig_scatter.add_trace(
                go.Scatter(
                    x=cohort["avg_grade"],
                    y=cohort["completed_tasks"],
                    mode="markers",
                    name="Демо-поток",
                    marker=dict(
                        size=8.5,
                        color=COLORS["violet"],
                        opacity=0.58,
                        line=dict(width=0.8, color="rgba(255,255,255,0.85)"),
                    ),
                    text=cohort["student_id"],
                    hovertemplate="Студент %{text}<br>Балл: %{x:.2f}<br>Задач: %{y}<extra></extra>",
                )
            )
            fig_scatter.add_trace(
                go.Scatter(
                    x=[my_grade],
                    y=[my_tasks],
                    mode="markers",
                    name="Вы",
                    marker=dict(
                        size=17,
                        color=COLORS["coral"],
                        symbol="star",
                        line=dict(width=1.5, color="#FFFFFF"),
                    ),
                    hovertemplate="<b>Вы</b><br>Балл: %{x:.2f}<br>Задач: %{y}<extra></extra>",
                )
            )
            style_plot(fig_scatter, title="Балл и закрытые задачи", height=345, bottom_margin=70)
            fig_scatter.update_layout(
                xaxis_title="Средний балл",
                yaxis_title="Закрытые задачи",
                legend=legend, separators=", ",
            )
            fig_scatter.update_xaxes(range=[1.8, 5.2], fixedrange=True)
            fig_scatter.update_yaxes(range=[-1.5, 21.5], fixedrange=True)
            st.plotly_chart(fig_scatter, theme=None, config=chart_config)

    with st.expander("Сводная таблица по потоку"):
        summary_df = pd.DataFrame(
            {
                "Показатель": ["Средний балл", "Закрытые задачи"],
                "Ваше значение": [round(my_grade, 2), my_tasks],
                "Среднее по потоку": [round(avg_cohort_grade, 2), round(avg_cohort_tasks, 1)],
                "Медиана потока": [
                    round(float(cohort["avg_grade"].median()), 2),
                    round(float(cohort["completed_tasks"].median()), 1),
                ],
                "Ваш перцентиль": [f"{grade_percentile:.0f}%", f"{tasks_percentile:.0f}%"],
            }
        )
        st.dataframe(summary_df, width="stretch", hide_index=True)


def check_answer(
    student_answer: str,
    question_key: str = "overfitting",
) -> Tuple[int, List[str]]:
    """
    Имитирует проверку экзаменационного ответа ИИ-наставником по ключевым концепциям.
    Возвращает кортеж (оценка от 0 до 100, список рекомендаций).
    """
    text = (student_answer or "").strip().lower()
    question_cfg = EXAM_QUESTIONS.get(question_key, EXAM_QUESTIONS["overfitting"])
    criteria = question_cfg["criteria"]

    if not text:
        return 0, ["Ответ пустой. Напишите хотя бы 2–3 предложения, раскрывающие суть понятия."]

    matched = 0
    recommendations: List[str] = []

    for _, keywords, advice in criteria:
        if any(
            re.search(rf"\b{re.escape(keyword)}\b", text) if len(keyword) <= 2 else keyword in text
            for keyword in keywords
        ):
            matched += 1
        else:
            recommendations.append(advice)

    concept_score = int(round((matched / len(criteria)) * 85))
    word_count = len(text.split())
    if word_count >= 25:
        depth_bonus = 15
    elif word_count >= 12:
        depth_bonus = 10
    elif word_count >= 6:
        depth_bonus = 5
    else:
        depth_bonus = 0
        recommendations.append("Ответ слишком короткий — постарайтесь раскрыть мысль подробнее и привести пример.")

    score = min(100, concept_score + depth_bonus) if matched else 0
    if not recommendations:
        recommendations.append(
            "В ответе найдены ключевые слова по всем критериям. Сверьте точность формулировок с примером."
        )
    return score, recommendations


def _fill_sample_answer(answer_key: str, sample_text: str) -> None:
    st.session_state[answer_key] = sample_text
    st.session_state[f"input_{answer_key}"] = sample_text


def render_ai_tutor() -> None:
    """Модуль 3: ИИ-тренажёр экзамена с проверкой ответа и советами."""
    init_cabinet_state()

    st.subheader("ИИ-тренажёр экзамена")
    st.caption("Тренировочная проверка по ключевым словам и длине ответа.")

    question_keys = list(EXAM_QUESTIONS)
    st.session_state.setdefault("ai_tutor_question_key", question_keys[0])
    with st.container(key="panel-tutor-question", border=True):
        selected_key = st.selectbox(
            "Тема вопроса",
            options=question_keys,
            format_func=lambda key: EXAM_QUESTIONS[key]["title"],
            **cabinet_input("ai_tutor_question_key"),
        )
        q_info = EXAM_QUESTIONS[selected_key]
        answer_state_key = f"ai_tutor_answer_{selected_key}"

        st.markdown(f"**{q_info['question']}**")
        with st.expander("Подсказка"):
            st.write(q_info["hint"])
        with st.expander("Пример ответа"):
            st.write(q_info["sample_answer"])
            st.button(
                "Подставить пример вместо моего ответа",
                key=f"ai_tutor_sample_btn_{selected_key}",
                on_click=_fill_sample_answer,
                args=(answer_state_key, q_info["sample_answer"]),
            )

        st.session_state.setdefault(answer_state_key, "")
        answer_text = st.text_area(
            "Ваш ответ",
            height=135,
            placeholder="Ответьте своими словами и приведите пример.",
            **cabinet_input(answer_state_key),
        )

        if st.button("Проверить ответ", type="primary", key="ai_tutor_submit_btn"):
            if not answer_text.strip():
                st.warning("Напишите ответ, чтобы начать проверку.")
            else:
                score, recommendations = check_answer(answer_text, question_key=selected_key)
                result = {
                    "question_title": q_info["title"],
                    "answer": answer_text.strip(),
                    "score": score,
                    "recommendations": recommendations,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                }
                st.session_state.ai_tutor_last_result = result
                st.session_state.ai_tutor_history.append(result)
                notify_ai_tutor_score(score, q_info["title"])

    last_result = next(
        (
            result for result in reversed(st.session_state.ai_tutor_history)
            if result["question_title"] == q_info["title"]
        ),
        None,
    )
    if last_result is not None:
        with st.container(key="panel-tutor-result", border=True):
            result_col, recs_col = st.columns([1.2, 3], vertical_alignment="top")
            score = last_result["score"]
            with result_col:
                st.metric("Последняя проверка", f"{score} / 100")
                st.progress(score / 100.0)
            with recs_col:
                if last_result.get("answer") != answer_text.strip():
                    st.caption("Результат относится к предыдущей версии ответа.")
                st.markdown("**Разбор по критериям**")
                st.info("\n".join(f"- {tip}" for tip in last_result["recommendations"]))

    if st.session_state.ai_tutor_history:
        with st.expander(f"История попыток · последние {min(len(st.session_state.ai_tutor_history), 10)}"):
            hist_df = pd.DataFrame(
                [
                    {
                        "Время": r["timestamp"],
                        "Тема": r["question_title"],
                        "Оценка": f"{r['score']} / 100",
                    }
                    for r in reversed(st.session_state.ai_tutor_history[-10:])
                ]
            )
            st.dataframe(hist_df, width="stretch", hide_index=True)


def _submit_appeal() -> None:
    state = st.session_state
    reason = state.appeal_reason.strip()
    if state.appeal_expected_grade <= state.appeal_current_grade:
        state.appeal_notice = (False, "Укажите желаемую оценку выше текущей.")
        return
    if len(reason) < 10:
        state.appeal_notice = (False, "Опишите основание для пересмотра. Нужно минимум 10 символов.")
        return

    appeal_id = f"APP-{len(state.appeals) + 1:03d}"
    state.appeals.append(
        {
            "id": appeal_id,
            "subject": state.appeal_subject,
            "current_grade": state.appeal_current_grade,
            "expected_grade": state.appeal_expected_grade,
            "reason": reason,
            "status": "Демо-заявка",
            "created_at": datetime.now().strftime("%d.%m.%Y %H:%M"),
        }
    )
    state.appeal_reason = ""
    state.appeal_notice = (True, f"Демо-заявка {appeal_id} сохранена.")


def render_appeal() -> None:
    init_cabinet_state()

    st.subheader("Апелляция оценки")
    st.caption("Демо-заявки сохраняются в текущей сессии. Преподаватель их не получает.")
    notice = st.session_state.pop("appeal_notice", None)
    if notice and notice[0]:
        st.info(notice[1])

    with st.form("grade_appeal_form"):
        subject_col, current_col, expected_col = st.columns([2, 1, 1])
        subject_col.selectbox("Предмет", options=APPEAL_SUBJECTS, key="appeal_subject")
        current_col.selectbox("Текущая оценка", options=[2, 3, 4], index=1, key="appeal_current_grade")
        expected_col.selectbox("Желаемая оценка", options=[3, 4, 5], index=1, key="appeal_expected_grade")

        st.text_area(
            "Основание для пересмотра",
            height=115,
            placeholder="Укажите, какие критерии или задания нужно пересмотреть и почему.",
            key="appeal_reason",
        )
        st.form_submit_button("Сохранить демо-заявку", type="primary", on_click=_submit_appeal)
        if notice and not notice[0]:
            st.error(notice[1])

    with st.expander(
        f"Сохранённые заявки ({len(st.session_state.appeals)})",
        expanded=bool(st.session_state.appeals),
    ):
        if not st.session_state.appeals:
            st.caption("Здесь появятся сохранённые заявки.")
        for appeal in reversed(st.session_state.appeals):
            st.html(
                f"""
                <article class="support-card">
                    <div class="support-title">{escape(appeal['subject'])} · {appeal['current_grade']} → {appeal['expected_grade']}</div>
                    <div class="badge-inline">{escape(appeal['id'])} · {escape(appeal['created_at'])}</div>
                    <div class="support-desc">{escape(appeal['reason']).replace(chr(10), "<br>")}</div>
                </article>
                """
            )
