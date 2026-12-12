"""Exploratory views of the labelled cohort and saved validation results."""
from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from student_fields import PROGRAM_LABELS
from theme import COLORS, metric_grid, model_label, page_header, style_plot, symbol

FACTORS = {
    "attendance_pct": "Посещаемость, %",
    "sem1_gpa": "GPA за первый семестр",
    "sem1_credits_passed_pct": "Сданные кредиты, %",
    "study_hours_week": "Самостоятельная учёба, ч/нед.",
    "stress_index": "Уровень стресса, баллы",
    "part_time_job_hours": "Оплачиваемая работа, ч/нед.",
    "lms_logins_week": "Входы в LMS за неделю",
    "ai_tool_hours_week": "Использование ИИ, ч/нед.",
    "admission_score": "Вступительный балл",
    "financial_aid_usd_k": "Финансовая помощь, тыс. $",
    "commute_km": "Расстояние до вуза, км",
}
OUTCOMES = {0: "Продолжают учёбу", 1: "Отчислены"}
SERIES = {0: COLORS["violet"], 1: COLORS["coral"]}
MODEL_COLORS = {
    "LogisticRegression": COLORS["indigo"],
    "RandomForest": "#A788EB",
    "MLP_neural_network": COLORS["coral"],
    "CatBoost": "#3274E5",
}
MODEL_METRICS = {
    "macro_f1": "Macro-F1",
    "recall_class_1": "Полнота",
    "precision_class_1": "Точность",
    "accuracy": "Верные прогнозы",
}


@st.cache_data(show_spinner=False)
def _load_csv(path: Path, modified: int) -> pd.DataFrame:
    return pd.read_csv(path)


def _number(value, digits=0):
    if pd.isna(value):
        return "—"
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def _percent(fraction):
    return f"{_number(100 * fraction, 1)}%" if pd.notna(fraction) else "—"


def _chart(fig, key, height=290, *, right=10):
    style_plot(fig, title="", height=height, bottom_margin=12)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(
        margin=dict(l=4, r=right, t=10, b=12), separators=", ",
        legend=dict(orientation="h", x=0, y=1.04, yanchor="bottom", font_size=11),
    )
    st.plotly_chart(fig, theme=None, key=key, config={
        "displaylogo": False, "scrollZoom": False, "displayModeBar": False,
    })


def _heading(title, caption=""):
    note = f"<p>{escape(caption)}</p>" if caption else ""
    st.html(f'<div class="chart-heading"><h2>{escape(title)}</h2>{note}</div>')


def _reset_filters():
    st.session_state.eda_programs = []
    st.session_state.eda_scholarship = "Все"
    st.session_state.eda_debt = "Все"


def _filter_cohort(df):
    with st.container(key="eda-filters"):
        program, grant, debt, reset = st.columns([2.25, 1.25, 1.3, 0.9], vertical_alignment="bottom")
        programs = program.multiselect(
            "Программы", sorted(df.program.dropna().unique(), key=lambda p: PROGRAM_LABELS.get(p, p)),
            format_func=lambda p: PROGRAM_LABELS.get(p, p),
            placeholder="Все программы", key="eda_programs",
        )
        scholarship = grant.selectbox("Стипендия", ["Все", "Есть", "Нет"], key="eda_scholarship")
        payment = debt.selectbox("Просрочка оплаты", ["Все", "Есть", "Нет"], key="eda_debt")
        reset.button("Сбросить", icon=":material/restart_alt:", key="eda_reset", width="stretch",
                     on_click=_reset_filters, disabled=not programs and scholarship == payment == "Все")
    mask = pd.Series(True, index=df.index)
    if programs:
        mask &= df.program.isin(programs)
    if scholarship != "Все":
        mask &= df.scholarship == int(scholarship == "Есть")
    if payment != "Все":
        mask &= df.tuition_debt == int(payment == "Есть")
    return df.loc[mask]


def _overview_metrics(df, total):
    dropped = int(df.dropout.sum())
    metric_grid([
        ("groups", "Студентов", _number(len(df)), f"Из {_number(total)} в выборке" if len(df) < total else "Все программы"),
        ("person_remove", "Доля отчислений", _percent(df.dropout.mean()), f"Отчислены {_number(dropped)} чел."),
        ("school", "Средний GPA", _number(df.sem1_gpa.mean(), 2), f"Медиана {_number(df.sem1_gpa.median(), 2)}"),
        ("event_available", "Посещаемость", _percent(df.attendance_pct.mean() / 100), f"Сдано кредитов {_percent(df.sem1_credits_passed_pct.mean() / 100)}"),
    ])


def _compare_to_cohort(selected, full):
    share = selected.dropout.mean()
    baseline = full.dropout.mean()
    delta = (share - baseline) * 100
    if abs(delta) < .05:
        comparison = "Разница меньше 0,1 п. п."
    else:
        direction = "выше" if delta > 0 else "ниже"
        comparison = f"В группе доля на {_number(abs(delta), 1)} п. п. {direction}."
    st.html(
        f'<div class="cohort-comparison">{symbol("compare_arrows")}<span>'
        f'Доля отчислений в группе из {_number(len(selected))} чел. — <b>{_percent(share)}</b>, '
        f'во всём потоке — <b>{_percent(baseline)}</b>. {comparison}</span></div>'
    )


def _program_summary(df):
    return df.groupby("program", dropna=False).agg(
        students=("dropout", "size"), dropped=("dropout", "sum"), rate=("dropout", "mean"),
        gpa=("sem1_gpa", "mean"), attendance=("attendance_pct", "mean"),
        credits=("sem1_credits_passed_pct", "mean"), stress=("stress_index", "mean"),
    ).rename(index=PROGRAM_LABELS).rename_axis("Программа")


def _program_chart(summary):
    _heading("Отчисления по программам")
    mode = st.radio("Как сравнивать программы", ["Доля", "Число студентов"], horizontal=True,
                    key="eda_program_mode", label_visibility="collapsed")
    is_rate = mode == "Доля"
    ranked = summary.sort_values("rate" if is_rate else "dropped")
    values = ranked.rate * 100 if is_rate else ranked.dropped
    labels = [_percent(v) for v in ranked.rate] if is_rate else [_number(v) for v in values]
    names = [str(n).replace(" и гуманитарные науки", " и<br>гуманитарные науки")
             .replace("Компьютерные науки", "Компьютерные<br>науки")
             .replace("Естественные науки", "Естественные<br>науки")
             .replace("Медицинские науки", "Медицинские<br>науки") for n in ranked.index]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h", text=labels, textposition="outside", cliponaxis=False,
        textfont=dict(size=12, color="#3D3059"), marker_color=COLORS["violet"],
        customdata=ranked[["dropped", "students", "rate"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>Отчислены %{customdata[0]:.0f} из %{customdata[1]:.0f}"
                      "<br>Доля %{customdata[2]:.1%}<extra></extra>",
    ))
    fig.update_layout(bargap=max(.40, 1 - len(ranked) * .075))
    fig.update_xaxes(range=[0, max(1, float(values.max())) * 1.02], visible=False)
    fig.update_yaxes(showgrid=False, tickfont_size=11, ticksuffix="  ")
    _chart(fig, "eda_rank", height=326, right=53)
    if is_rate:
        st.caption("Доля отчисленных среди студентов каждой программы.")
    else:
        st.caption("Число отчисленных с учётом размера каждой программы.")


def _heatmap_data(df):
    attendance = pd.cut(df.attendance_pct, [-np.inf, 60, 75, 90, np.inf], right=False,
                        labels=["<60", "60–<75", "75–<90", "≥90"])
    grades = pd.cut(df.sem1_gpa, [-np.inf, 2, 2.5, 3, np.inf], right=False,
                    labels=["<2", "2–<2,5", "2,5–<3", "≥3"])
    grouped = df.groupby([grades, attendance], observed=False).dropout
    counts = grouped.size().unstack()
    dropped = grouped.sum().unstack()
    return counts, dropped, dropped.div(counts.where(counts > 0))


def _heatmap(df):
    _heading("Посещаемость и GPA", "Доля отчислений в каждой группе")
    counts, dropped, rates = _heatmap_data(df)
    labels = []
    for row in rates.index:
        labels.append([_percent(rates.loc[row, col]) if counts.loc[row, col] else "—"
                       for col in rates.columns])
    fig = go.Figure(go.Heatmap(
        x=list(rates.columns), y=list(rates.index), z=rates.to_numpy(),
        zmin=0, zmax=1, xgap=4, ygap=4, showscale=False,
        colorscale=[[0, "#F2ECFC"], [.25, "#D5C2F3"], [.50, "#A583DE"],
                    [.75, "#744BC1"], [1, "#422774"]],
        customdata=np.stack([dropped, counts], axis=-1), hoverongaps=False,
        hovertemplate="GPA %{y}<br>Посещаемость %{x}%<br>Отчислены %{customdata[0]} из "
                      "%{customdata[1]}<br>Доля %{z:.1%}<extra></extra>",
    ))
    for i, row in enumerate(rates.index):
        for j, col in enumerate(rates.columns):
            size = counts.loc[row, col]
            color = "white" if rates.loc[row, col] >= .56 else "#322245"
            sample = f"<br><span style='font-size:10px'>{_number(size)} чел.</span>" if size else ""
            fig.add_annotation(x=j, y=i, text=labels[i][j] + sample, showarrow=False,
                               font=dict(color=color, size=12))
    fig.update_xaxes(type="category", title_text="Посещаемость, %", tickfont_size=11, tickangle=0, showgrid=False)
    fig.update_yaxes(type="category", title_text="GPA", tickfont_size=11, showgrid=False)
    _chart(fig, "eda_matrix", height=335)
    st.caption("Чем темнее ячейка, тем выше доля. В малых группах один случай заметно меняет процент.")


def _overview(df):
    summary = _program_summary(df)
    left, right = st.columns([1.08, 1])
    with left, st.container(key="panel-rank", border=True):
        _program_chart(summary)
    with right, st.container(key="panel-matrix", border=True):
        _heatmap(df)
    with st.container(key="panel-details", border=True):
        _heading("Сводка по программам", "Средние показатели за первый семестр")
        table = summary.sort_values("rate", ascending=False).reset_index()
        table["rate"] *= 100
        table = table.rename(columns={
            "students": "Студентов", "dropped": "Отчислены", "rate": "Доля, %",
            "gpa": "GPA", "attendance": "Посещаемость, %", "credits": "Кредиты, %",
            "stress": "Стресс, баллы",
        })
        st.dataframe(table.round(2), hide_index=True, width="stretch")
        st.download_button("Скачать сводку CSV", table.round(3).to_csv(index=False).encode("utf-8-sig"),
                           "orbita_programs.csv", mime="text/csv", icon=":material/download:", on_click="ignore")


def _distributions(df):
    factor = st.selectbox("Показатель для сравнения", list(FACTORS), format_func=FACTORS.get,
                          key="eda_factor_select")
    clean = df.dropna(subset=[factor])
    if clean.empty:
        st.info("У выбранной группы нет значений этого показателя.")
        return
    groups = clean.groupby("dropout")[factor]
    box, hist = go.Figure(), go.Figure()
    # Both groups use the same intervals and their own denominator.
    edges = np.histogram_bin_edges(clean[factor], bins=14)
    centers = (edges[:-1] + edges[1:]) / 2
    intervals = [
        f"[{_number(lo, 2)}; {_number(hi, 2)}{']' if i == len(centers) - 1 else ')'}"
        for i, (lo, hi) in enumerate(zip(edges, edges[1:]))
    ]
    for code, values in groups:
        name, color = OUTCOMES[code], SERIES[code]
        box.add_trace(go.Box(y=values, name=name, marker_color=color, boxpoints="outliers",
                             quartilemethod="linear", marker_size=3))
        counts = np.histogram(values, bins=edges)[0]
        hist.add_trace(go.Bar(
            x=centers, y=counts / len(values) * 100, name=name, marker_color=color,
            customdata=counts, text=intervals, textposition="none", opacity=.85,
            hovertemplate="<b>%{fullData.name}</b><br>Интервал %{text}"
                          "<br>%{customdata} чел. · %{y:.1f}% группы<extra></extra>",
        ))
    left, right = st.columns(2)
    with left, st.container(key="panel-distribution", border=True):
        _heading("Распределение значений", "Доля студентов внутри каждой группы")
        hist.update_layout(barmode="group", bargap=.12)
        hist.update_yaxes(ticksuffix="%", rangemode="tozero")
        hist.update_xaxes(title_text=FACTORS[factor], showgrid=False)
        _chart(hist, "eda_histogram", 315)
    with right, st.container(key="panel-box", border=True):
        _heading("Медиана и разброс", "Внутри прямоугольника — центральные 50% значений")
        box.update_layout(showlegend=False)
        box.update_yaxes(title_text=FACTORS[factor])
        box.update_xaxes(tickfont_size=11)
        _chart(box, "eda_box", 315)
    summary = groups.agg(["count", "mean", "median", "min", "max"])
    summary = summary.rename(index=OUTCOMES, columns={
        "count": "Студентов", "mean": "Среднее", "median": "Медиана", "min": "Минимум", "max": "Максимум"
    }).rename_axis("Группа").reset_index()
    st.dataframe(summary.round(2), hide_index=True, width="stretch")


def _rates_by_group(df, categories):
    return df.groupby(categories, observed=True).dropout.agg(["size", "sum", "mean"])


def _rate_bars(grouped, key, color):
    if grouped.empty:
        st.info("В этой группе нет наблюдений.")
        return
    fig = go.Figure(go.Bar(
        x=list(grouped.index), y=grouped["mean"] * 100, marker_color=color,
        text=[_percent(rate) for rate in grouped["mean"]], textposition="outside", cliponaxis=False,
        customdata=grouped[["sum", "size"]].to_numpy(),
        hovertemplate="%{x}<br>Отчислены %{customdata[0]} из %{customdata[1]}<br>%{y:.1f}%<extra></extra>",
    ))
    fig.update_xaxes(type="category", showgrid=False, tickfont_size=11)
    fig.update_yaxes(ticksuffix="%", range=[0, max(5, grouped["mean"].max() * 120)])
    fig.update_layout(bargap=.42)
    _chart(fig, key, 245)


def _work_and_finances(df):
    hours = pd.cut(df.part_time_job_hours, [-np.inf, 0, 10, 20, np.inf],
                   labels=["0 ч", "1–10 ч", "11–20 ч", ">20 ч"])
    stress = pd.cut(df.stress_index, [-np.inf, 4, 7, np.inf], right=False,
                    labels=["Ниже 4", "4–<7", "7 и выше"])
    metric_grid([
        ("work_outline", "Работа в неделю", f"{_number(df.part_time_job_hours.mean(), 1)} ч", "Включая тех, кто не работает"),
        ("psychology", "Средний стресс", _number(df.stress_index.mean(), 1), "По шкале от 1 до 10"),
        ("payments", "Со стипендией", _percent(df.scholarship.mean()), f"{_number(df.scholarship.sum())} чел."),
        ("credit_card", "С просрочкой", _percent(df.tuition_debt.mean()), f"{_number(df.tuition_debt.sum())} чел."),
    ])
    left, right = st.columns(2)
    with left, st.container(key="panel-work", border=True):
        _heading("Работа и отчисления", "Доля отчислений по часам работы в неделю")
        _rate_bars(_rates_by_group(df, hours), "eda_work", COLORS["violet"])
    with right, st.container(key="panel-stress", border=True):
        _heading("Стресс и отчисления", "Доля отчислений по уровню стресса")
        _rate_bars(_rates_by_group(df, stress), "eda_stress", COLORS["coral"])
    left, right = st.columns(2)
    with left, st.container(key="panel-money", border=True):
        _heading("Стипендия и оплата обучения", "Доля отчислений при разных условиях оплаты")
        fig = go.Figure()
        for code, group in df.groupby("scholarship"):
            grouped = _rates_by_group(group, "tuition_debt")
            fig.add_trace(go.Bar(
                name="Со стипендией" if code else "Без стипендии",
                x=["Есть просрочка" if val else "Без просрочки" for val in grouped.index],
                y=100 * grouped["mean"], marker_color=COLORS["indigo"] if code else "#B99BEB",
                customdata=grouped[["sum", "size"]].to_numpy(),
                hovertemplate="%{x}<br>%{fullData.name}<br>Отчислены %{customdata[0]} из "
                              "%{customdata[1]}<br>%{y:.1f}%<extra></extra>",
                text=[_percent(rate) for rate in grouped["mean"]], textposition="outside", cliponaxis=False,
            ))
        fig.update_layout(barmode="group", bargap=.3)
        peak = df.groupby(["scholarship", "tuition_debt"]).dropout.mean().max()
        fig.update_yaxes(ticksuffix="%", range=[0, max(5, 120 * peak)])
        fig.update_xaxes(showgrid=False)
        _chart(fig, "eda_payments", 285)
    with right, st.container(key="panel-study", border=True):
        _heading("Баланс учёбы и работы", "Медианы по группам с разной занятостью")
        medians = df.groupby(hours, observed=True)[["study_hours_week", "stress_index"]].median()
        medians.columns = ["Учёба, ч/нед.", "Стресс из 10"]
        medians.insert(0, "Студентов", df.groupby(hours, observed=True).size())
        st.dataframe(medians.round(1).rename_axis("Работа").reset_index(), hide_index=True, width="stretch")
        st.caption("Учёба включает время на самостоятельные занятия. Различия между группами могут зависеть и от других факторов.")


def _models(path):
    if not path.exists():
        st.info("Сравнение появится после обучения моделей.")
        return
    results = _load_csv(path, path.stat().st_mtime_ns)
    if results.empty or not {"model", "threshold", *MODEL_METRICS}.issubset(results):
        st.warning("В файле сравнения нет полного набора метрик.")
        return
    results = results.sort_values(["macro_f1", "recall_class_1"], ascending=False)
    names = results.model.map(model_label)
    winner = results.iloc[0]
    with st.container(key="panel-models", border=True):
        _heading("Качество моделей", "Сравнение на общей валидационной выборке · 20% размеченных данных")
        st.markdown(f"Лучший результат у модели **{names.iloc[0]}**. "
                    f"Macro-F1 **{_number(winner.macro_f1, 3)}** при пороге {_percent(winner.threshold)}.")
        fig = go.Figure()
        for index, (_, row) in enumerate(results.iterrows()):
            name = names.iloc[index]
            color = MODEL_COLORS.get(row["model"], "#945582")
            fig.add_trace(go.Bar(
                name=name, x=list(MODEL_METRICS.values()), y=[row[k] for k in MODEL_METRICS],
                marker_color=color, hovertemplate="%{fullData.name}<br>%{x} · %{y:.3f}<extra></extra>",
            ))
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        fig.update_xaxes(showgrid=False)
        fig.update_layout(barmode="group", bargap=.27)
        _chart(fig, "eda_models", 350)
        table = results[["model", *MODEL_METRICS, "threshold"]].copy()
        table["model"] = names
        table = table.rename(columns={"model": "Модель", **MODEL_METRICS, "threshold": "Порог"})
        st.dataframe(table.round(3), hide_index=True, width="stretch")
        if {"tp", "fp"}.issubset(results) and {"CatBoost", "LogisticRegression"}.issubset(results.model):
            by_model = results.set_index("model")
            cat, lr = by_model.loc["CatBoost"], by_model.loc["LogisticRegression"]
            st.markdown(
                f"**{model_label('CatBoost')}** выявил {_number(cat.tp)} случаев и дал {_number(cat.fp)} ложных сигналов. "
                f"**{model_label('LogisticRegression')}** выявила {_number(lr.tp)} случаев и дала {_number(lr.fp)} ложных сигналов."
            )
        st.caption("Порог каждой модели подобран по Macro-F1 на этой же выборке. Фильтры потока на эти результаты не влияют.")
    if {"tn", "fp", "fn", "tp"}.issubset(results):
        with st.expander("Сколько случаев нашла и пропустила каждая модель"):
            errors = results[["tp", "fn", "fp", "tn"]].copy()
            errors.insert(0, "Модель", names)
            errors.columns = ["Модель", "Найдено", "Пропущено", "Ложные сигналы", "Верно вне риска"]
            st.dataframe(errors, hide_index=True, width="stretch")
            st.caption("Первые два числа показывают, как распределились реальные случаи прекращения учёбы. "
                       "Два последних относятся к студентам, продолжившим обучение.")
    if "CatBoost" in set(results.model):
        with st.expander("Как обучался CatBoost"):
            st.write("CatBoost строит деревья последовательно. Каждое следующее корректирует предыдущие прогнозы. "
                     "Модель использует 19 признаков. Пол и программа передаются как категории. "
                     "Для баланса классов используются веса.")
            st.caption("400 деревьев глубины 6 · Скорость обучения 0,05 · Порог выбран по Macro-F1, "
                       "как и у остальных моделей.")
    with st.expander("Как читать метрики"):
        st.markdown(
            "**Macro-F1** — среднее F1 двух классов с одинаковым весом.\n\n"
            "**Полнота** — какую долю отчисленных модель отнесла к группе риска.\n\n"
            "**Точность** — какая доля студентов из прогнозируемой группы риска была отчислена.\n\n"
            "**Верные прогнозы** — доля совпадений с фактическим исходом среди всех студентов."
        )


def render_eda(train_path: Path, comparison_path: Path) -> None:
    page_header("Аналитика потока", "Успеваемость и отчисления по данным синтетической выборки.")
    # Streamlit discards widgets that were not rendered in the previous view.
    for key in ("eda_programs", "eda_scholarship", "eda_debt", "eda_program_mode", "eda_factor_select"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    view = st.radio("Раздел аналитики", ["Обзор", "Успеваемость", "Нагрузка и финансы", "Модели"],
                    horizontal=True, key="eda_view", label_visibility="collapsed")
    if view == "Модели":
        _models(comparison_path)
        return
    if not train_path.exists():
        st.warning("Файл обучающей выборки не найден.")
        return
    df = _load_csv(train_path, train_path.stat().st_mtime_ns)
    needed = {"dropout", "program", "tuition_debt", "scholarship", *FACTORS}
    missing = needed.difference(df)
    if missing:
        st.warning("В файле данных отсутствуют столбцы " + ", ".join(sorted(missing)) + ".")
        return
    labelled = df[df.dropout.isin([0, 1])]
    if labelled.empty:
        st.info("В выборке нет студентов с известным исходом обучения.")
        return
    cohort = _filter_cohort(labelled)
    if cohort.empty:
        st.info("Нет студентов с таким сочетанием условий. Измените фильтры или нажмите «Сбросить».")
        return
    if len(cohort) < len(labelled):
        _compare_to_cohort(cohort, labelled)
    elif view == "Нагрузка и финансы":
        st.caption(f"В выбранной группе {_number(len(cohort))} чел. · Доля отчислений {_percent(cohort.dropout.mean())}")
    if view == "Нагрузка и финансы":
        _work_and_finances(cohort)
    else:
        _overview_metrics(cohort, len(labelled))
        if view == "Обзор":
            _overview(cohort)
        else:
            _distributions(cohort)
