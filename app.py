from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from batch import render_batch
from eda import render_eda
from student_fields import (
    BINARY_FIELDS, BINARY_LABELS, CATEGORIES, FEATURE_LABELS, PROGRAM_LABELS, SCHOOL_GRADE_FIELD,
    feature_sections, gpa_to_school_grade, numeric_limits, school_grade_to_gpa,
)
from notifications import (
    get_risk_zone,
    init_notification_state,
    notify_risk_zone_change,
    notify_tracker_deadlines,
    render_notification_center,
    render_sidebar_settings,
)
from student_cabinet import (
    init_cabinet_state,
    render_ai_tutor,
    render_appeal,
    render_stats,
    render_tracker,
)
from theme import (
    apply_theme, brand, breadcrumbs, diagnostic_header, format_risk, model_label, model_summary, page_header,
    profile_card, rail_profile, show_forecast, show_plan, symbol,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
ALTERNATIVE_PATH = ROOT / "models" / "comparison_model.joblib"
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
COMPARISON_PATH = ROOT / "model_comparison.csv"

st.set_page_config(page_title="Орбита · Поддержка студентов", page_icon=":material/orbit:", layout="wide")
apply_theme()

DEMO_STUDENT_PRESETS = {
    "low": {
        "label": "Низкий риск",
        "values": {
            "sem1_gpa": 2.8,
            "sem1_credits_passed_pct": 82.2,
            "attendance_pct": 82.1,
            "study_hours_week": 11.5,
            "lms_logins_week": 5.6,
            "ai_tool_hours_week": 1.9,
            "tuition_debt": 0,
            "financial_aid_usd_k": 4.3,
            "scholarship": 1,
            "part_time_job_hours": 5.8,
            "stress_index": 5.0
        }
    },
    "medium": {
        "label": "Зона внимания",
        "values": {
            "sem1_gpa": 2.5,
            "sem1_credits_passed_pct": 70.4,
            "attendance_pct": 70.5,
            "study_hours_week": 8.5,
            "lms_logins_week": 4.9,
            "ai_tool_hours_week": 1.9,
            "tuition_debt": 0,
            "financial_aid_usd_k": 1.7,
            "scholarship": 0,
            "part_time_job_hours": 17.2,
            "stress_index": 6.3
        }
    },
    "high": {
        "label": "Высокий риск",
        "values": {
            "sem1_gpa": 2.3,
            "sem1_credits_passed_pct": 65.9,
            "attendance_pct": 69.0,
            "study_hours_week": 8.0,
            "lms_logins_week": 3.6,
            "ai_tool_hours_week": 1.3,
            "tuition_debt": 1,
            "financial_aid_usd_k": 2.9,
            "scholarship": 0,
            "part_time_job_hours": 14.4,
            "stress_index": 6.7
        }
    }
}


def feature_label(feature):
    if feature == SCHOOL_GRADE_FIELD:
        return "Средний балл в школе (2–5)"
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").capitalize())


@st.cache_resource(show_spinner=False)
def load_model(path, modified):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_defaults(path, modified):
    return pd.read_csv(path).drop(columns=["id", "dropout"], errors="ignore")


def prediction_bundle():
    # Analytics and the cabinet also work when the model is being retrained.
    try:
        bundle = load_model(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
        return (bundle["model"], bundle["feature_cols"], float(bundle["threshold"]),
                str(bundle.get("model_name", "Классификатор")))
    except FileNotFoundError:
        st.error("Для прогноза нужна модель. Запустите `python train.py` из папки проекта.")
    except Exception as exc:
        st.error(f"Не удалось загрузить модель: {exc}")
    return None


def support_plan(row):
    actions = []
    if (
        row.get("sem1_gpa", 5) < 2.5
        or row.get("sem1_credits_passed_pct", 100) < 60
        or row.get("attendance_pct", 100) < 70
    ):
        actions.append((
            "Академическая поддержка",
            "Предложить наставника, консультации преподавателей и индивидуальный план закрытия задолженностей.",
        ))
    if (
        row.get("tuition_debt", 0) == 1
        or row.get("part_time_job_hours", 0) >= 20
        or row.get("financial_aid_usd_k", 1) < 1
    ):
        actions.append((
            "Финансовая поддержка",
            "Предложить консультацию по стипендиям, материальной помощи и доступным вариантам оплаты.",
        ))
    if row.get("stress_index", 0) >= 7:
        actions.append((
            "Психологическая и социальная поддержка",
            "Предложить конфиденциальную консультацию психолога и встречу с куратором.",
        ))
    if not actions:
        actions.append((
            "Профилактическая поддержка",
            "Предложить регулярную встречу с куратором и рассказать о доступных ресурсах университета.",
        ))
    return actions


def apply_preset(preset_key):
    for feature, value in DEMO_STUDENT_PRESETS[preset_key]["values"].items():
        st.session_state.draft[feature] = value
        st.session_state[f"manual_{feature}"] = (
            gpa_to_school_grade(value) if feature == SCHOOL_GRADE_FIELD else value
        )
    st.session_state["active_preset"] = preset_key


def reset_inputs(features):
    st.session_state.draft = {}
    st.session_state.active_preset = None
    st.session_state.pop("last_prediction", None)
    if st.session_state.risk_origin == "По последнему прогнозу":
        st.session_state.current_risk = None
    for feature in features:
        st.session_state.pop(f"manual_{feature}", None)


def save_feature(feature):
    value = st.session_state[f"manual_{feature}"]
    st.session_state.draft[feature] = (
        school_grade_to_gpa(value) if feature == SCHOOL_GRADE_FIELD else value
    )
    st.session_state["active_preset"] = None


def feature_input(column, feature, defaults):
    key = f"manual_{feature}"
    series = defaults[feature] if defaults is not None and feature in defaults else None
    state = st.session_state
    options = None
    mapping = {}
    if feature in BINARY_FIELDS:
        options, mapping = [0, 1], BINARY_LABELS
    elif feature in CATEGORIES:
        mapping = CATEGORIES[feature]
        options = sorted(series.dropna().unique()) if series is not None else sorted(mapping)
    params = dict(key=key, on_change=save_feature, args=(feature,))
    if options:
        state.setdefault(key, state.draft.get(feature, options[0]))
        return column.selectbox(feature_label(feature), options,
                                format_func=lambda value: mapping.get(value, value), **params)
    values = pd.to_numeric(series, errors="coerce").dropna() if series is not None else []
    default = float(values.median()) if len(values) else 0.0
    model_default = default
    low, high = numeric_limits(feature)
    if feature == SCHOOL_GRADE_FIELD:
        default = gpa_to_school_grade(default)
        low, high = 2.0, 5.0
    initial = state.draft.get(feature, default)
    if feature == SCHOOL_GRADE_FIELD and feature in state.draft:
        initial = gpa_to_school_grade(initial)
    state.setdefault(key, initial)
    if state[key] < low:
        state[key] = low
    if high is not None and state[key] > high:
        state[key] = high
    whole_number = feature in {"age_at_enrollment", "admission_score"}
    step = 1.0 if whole_number or feature.endswith("_pct") else 0.1
    precision = "%.0f" if whole_number else "%.2f" if feature.endswith("_gpa") else "%.1f"
    value = column.number_input(feature_label(feature), min_value=low, max_value=high,
                                step=step, format=precision,
                                help="Введённый балл 1–5 переводится в шкалу модели GPA 0–4."
                                if feature == SCHOOL_GRADE_FIELD else None, **params)
    if feature == SCHOOL_GRADE_FIELD:
        return school_grade_to_gpa(value) if feature in state.draft else model_default
    return value


def calculate_risk(row, model, features):
    frame = pd.DataFrame([row], columns=features)
    positive_index = list(model.classes_).index(1)
    return float(model.predict_proba(frame)[0][positive_index])


def compare_student_scores(row, primary_name, primary_risk, primary_threshold):
    # The second score is for comparison only. Never write it into the student's profile.
    if not ALTERNATIVE_PATH.is_file():
        return
    with st.container(key="panel-student-comparison"):
        comparison_name = "CatBoost" if primary_name != "CatBoost" else "LogisticRegression"
        if not st.toggle(f"Сравнить с {model_label(comparison_name)}", key="compare_student_models"):
            return
        try:
            alternative = load_model(ALTERNATIVE_PATH, ALTERNATIVE_PATH.stat().st_mtime_ns)
            other_risk = calculate_risk(row, alternative["model"], alternative["feature_cols"])
        except Exception as exc:
            st.warning(f"Сравнение временно недоступно. Проверьте установку зависимостей. {exc}")
            return
        scores = [
            (primary_name, primary_risk, primary_threshold),
            (alternative["model_name"], other_risk, alternative["threshold"]),
        ]
        for column, (name, value, cutoff) in zip(st.columns(2), scores):
            column.metric(model_label(name), format_risk(value))
            decision = "В группе риска" if value >= cutoff else "Ниже порога"
            column.caption(f"{decision} · Порог {cutoff:.0%}")
        st.caption("У каждой модели свой порог. Для профиля и уведомлений используется "
                   f"основной прогноз модели «{model_label(primary_name)}».")


def diagnostic_page():
    predictor = prediction_bundle()
    if predictor is None:
        return
    model, features, threshold, model_name = predictor
    diagnostic_header(len(features))
    state = st.session_state
    state.setdefault("draft", {})
    defaults = None
    if TRAIN_PATH.exists():
        try:
            defaults = load_defaults(TRAIN_PATH, TRAIN_PATH.stat().st_mtime_ns)
        except Exception as exc:
            st.warning(f"Не удалось загрузить исходные значения: {exc}")

    main, side = st.columns([1.86, 1], gap="medium")
    with main, st.container(key="panel-inputs"):
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute",
                          key="input-title"):
            st.html(f'<h2 class="panel-title">{symbol("tune")} Данные студента</h2>', width="content")
            st.button("Сбросить", icon=":material/restart_alt:", type="tertiary",
                      key="reset-fields", on_click=reset_inputs, args=(features,),
                      disabled=not state.draft and not state.get("last_prediction"))
        st.html('<p class="scenario-hint">Выберите пример или измените показатели вручную.</p>')
        with st.container(horizontal=True, key="scenario-buttons", gap="small"):
            for key, icon in (("low", "trending_down"), ("medium", "adjust"), ("high", "trending_up")):
                selected = state.get("active_preset") == key
                st.button(DEMO_STUDENT_PRESETS[key]["label"],
                          icon=":material/check_circle:" if selected else f":material/{icon}:",
                          key=f"preset_{key}_btn", on_click=apply_preset, args=(key,),
                          type="primary" if selected else "secondary", width="stretch")
        row = {}
        sections = feature_sections(features)
        tabs = st.tabs([title for title, _ in sections])
        for tab, (_, group) in zip(tabs, sections):
            with tab:
                for start in range(0, len(group), 2):
                    for column, feature in zip(st.columns(2), group[start:start + 2]):
                        row[feature] = feature_input(column, feature, defaults)

    with side, st.container(key="panel-summary"):
        profile_card(state.student_name, row, PROGRAM_LABELS.get(row.get("program"), "Профиль студента"))
        submitted = st.button("Рассчитать прогноз", icon=":material/auto_awesome:",
                              type="primary", key="predict", width="stretch")
        if submitted:
            try:
                probability = calculate_risk(row, model, features)
            except Exception as exc:
                st.error(f"Не удалось рассчитать прогноз: {exc}")
            else:
                state["last_prediction"] = (dict(row), probability)
                state["current_risk"] = probability
                state["risk_origin"] = "По последнему прогнозу"
                notify_risk_zone_change(probability, state.student_name)
        prediction = state.get("last_prediction")
        is_current = prediction is not None and prediction[0] == row and state.risk_origin == "По последнему прогнозу"
        if is_current:
            probability = prediction[1]
            state.current_risk = probability
            show_forecast(probability, get_risk_zone(probability), threshold)
        elif prediction and state.risk_origin == "По последнему прогнозу":
            state.current_risk = None
            st.caption("Данные изменились. Рассчитайте прогноз заново, чтобы обновить план поддержки.")
        if not is_current:
            model_summary(model_name, threshold)
    if is_current:
        show_plan(support_plan(row), model_name, threshold)
        compare_student_scores(row, model_name, probability, threshold)


def csv_page():
    predictor = prediction_bundle()
    if predictor is not None:
        model, features, threshold, _ = predictor
        render_batch(TEST_PATH, model, features, threshold)


def set_profile_risk(value):
    st.session_state.current_risk = value
    st.session_state.profile_risk = value
    st.session_state.risk_origin = "Задано в профиле вручную"


def sync_profile_name():
    st.session_state.student_name = st.session_state.profile_name.strip() or "Студент"


def cabinet_page():
    state = st.session_state
    page_header("Личный кабинет", f"{state.student_name} · Задачи, успеваемость и обращения", artwork="orbit-reader.jpg")
    with st.expander("Настроить профиль", icon=":material/manage_accounts:"):
        left, right = st.columns(2)
        state.setdefault("profile_name", state.student_name)
        state.setdefault("profile_risk", 0.65 if state.current_risk is None else round(state.current_risk, 2))
        left.text_input("Имя студента", key="profile_name", on_change=sync_profile_name)
        def risk_changed():
            set_profile_risk(state.profile_risk)
        right.slider("Задать риск для демонстрации", 0.0, 1.0, step=0.01, key="profile_risk", on_change=risk_changed)
        if state.current_risk is None:
            st.caption("Прогноз появится после диагностики. Для демонстрации задайте риск вручную.")
        else:
            st.caption(f"Риск в профиле · {format_risk(state.current_risk)} · {state.risk_origin}")
        with st.container(horizontal=True):
            for value in (0.25, 0.65, 0.85):
                st.button(f"{value:.0%}", key=f"demo_risk_{value}", on_click=set_profile_risk, args=(value,))
    tabs = st.tabs(["Трекер", "Поток", "ИИ-тренажёр", "Апелляции"])
    for tab, render in zip(tabs, (render_tracker, render_stats, render_ai_tutor, render_appeal)):
        with tab:
            render()


@st.dialog("Уведомления", width="large", on_dismiss="rerun")
def notification_dialog():
    render_notification_center(st.session_state.current_risk, st.session_state.student_name)


@st.dialog("Как это работает")
def guide_dialog(section):
    guides = {
        "Диагностика": (
            ("Подготовьте данные", "Выберите один из трёх примеров или введите свои значения. Пример меняет показатели учёбы и нагрузки, сохраняя профиль поступающего."),
            ("Проверьте сводку", "В ней видны балл GPA по шкале от 0 до 4, посещаемость и доля сданных кредитов. Модель учитывает все вкладки, включая профиль."),
            ("Рассчитайте прогноз", "Вы увидите оценку риска и меры поддержки. Под планом можно сравнить модели. После изменения показателей запустите расчёт ещё раз."),
        ),
        "Групповая проверка": (
            ("Попробуйте пример", "Откройте 25 тестовых строк или скачайте образец CSV и заполните его своими данными."),
            ("Загрузите файл", "Сохраните заголовки столбцов. Можно использовать UTF-8 или Windows-1251 и разделять поля запятыми или точками с запятой."),
            ("Сравните прогнозы", "Фильтры и сортировка меняют таблицу на экране. В CSV сохраняются все строки в исходном порядке."),
        ),
        "Аналитика": (
            ("Выберите группу", "Отфильтруйте студентов по программе, стипендии и просрочке оплаты. Пустой список программ охватывает весь поток."),
            ("Сравните группы", "В обзоре показаны фактические отчисления в синтетической выборке. Доли на тепловой карте рассчитаны отдельно для каждой ячейки."),
            ("Проверьте качество модели", "Вкладка «Модели» сравнивает четыре алгоритма, включая CatBoost, на одних и тех же записях. Внизу можно раскрыть таблицу ошибок."),
        ),
        "Личный кабинет": (
            ("Настройте профиль", "Можно изменить имя и задать демонстрационную оценку риска. После диагностики появится результат модели."),
            ("Следите за учёбой", "В трекере отмечайте задачи и получайте баллы опыта. Во вкладке «Поток» можно сопоставить результаты с группой из 100 студентов."),
            ("Подготовьтесь к экзамену", "Тренажёр проверяет ответы по ключевым словам. Апелляции и задачи сохраняются только до конца текущей сессии."),
        ),
    }
    for i, (title, paragraph) in enumerate(guides[section], start=1):
        st.html(f'<div class="guide-step"><b>{i}</b><div><strong>{title}</strong><p>{paragraph}</p></div></div>')
    st.caption("Прогноз на синтетических данных помогает предложить добровольную поддержку.")


def analytics_page():
    render_eda(TRAIN_PATH, COMPARISON_PATH)


init_notification_state()
init_cabinet_state()
st.session_state.setdefault("current_risk", None)
st.session_state.setdefault("risk_origin", "Демонстрационное значение")
st.session_state.setdefault("student_name", "Иван И.")
notify_tracker_deadlines(st.session_state.tracker_tasks.values())
if st.session_state.current_risk is not None:
    notify_risk_zone_change(st.session_state.current_risk, st.session_state.student_name)

pages = [
    st.Page(diagnostic_page, title="Диагностика", icon=":material/monitor_heart:", default=True),
    st.Page(csv_page, title="Групповая проверка", icon=":material/table_chart:", url_path="batch"),
    st.Page(analytics_page, title="Аналитика", icon=":material/insert_chart:", url_path="analytics"),
    st.Page(cabinet_page, title="Личный кабинет", icon=":material/school:", url_path="cabinet"),
]
brand()
active = st.navigation(pages, position="sidebar", expanded=True)
with st.sidebar:
    st.html('<div class="rail-rule"></div>')
    rail_tools = st.container(key="rail-tools")
    render_sidebar_settings()
    with st.container(key="rail-footer"):
        rail_profile(st.session_state.student_name)

with st.container(horizontal=True, vertical_alignment="center", gap="small", key="topbar"):
    breadcrumbs(active.title)
    st.html('<span class="demo"><i></i>Демо-режим</span>', width="content")
    if st.button("Как это работает", icon=":material/help_outline:", type="tertiary", key="guide"):
        guide_dialog(active.title)
active.run()
st.html('<footer class="footer-note">Модель обучена на синтетических данных. Прогноз помогает предложить студенту добровольную поддержку.</footer>')


with rail_tools:
    unread = sum(not item["read"] for item in st.session_state.notifications)
    if st.button(f"Уведомления · {unread}", icon=":material/notifications:", width="stretch", key="open-inbox"):
        notification_dialog()
