from csv import Error as CsvError
from csv import reader
from html import escape
from io import StringIO

import numpy as np
import pandas as pd
import streamlit as st

from student_fields import BINARY_FIELDS, CATEGORIES, FEATURE_LABELS, feature_sections, numeric_limits
from theme import format_risk, metric_grid, page_header, symbol

SAMPLE_FILENAME = "sample_students.csv"
RESULT_LABELS = {
    "risk_probability": "Вероятность риска",
    "risk_class": "Класс риска",
}
EXTRA_LABELS = {"id": "ID студента", "dropout": "Отчислен"}
BINARY_COLUMNS = (*BINARY_FIELDS, "dropout")


def _reset_result_controls() -> None:
    st.session_state.pop("batch_risk_filter", None)
    st.session_state.pop("batch_risk_sort", None)


def remember_upload(widget_key: str = "batch_upload") -> None:
    state = st.session_state
    upload = state[widget_key]
    state.batch_source = (upload.name, upload.getvalue()) if upload is not None else None
    state.batch_is_example = False
    _reset_result_controls()


def forget_upload() -> None:
    state = st.session_state
    state.batch_source = None
    state.batch_is_example = False
    state.batch_upload_generation = state.get("batch_upload_generation", 0) + 1
    _reset_result_controls()


def _open_example(sample_bytes: bytes) -> None:
    forget_upload()
    st.session_state.batch_source = (SAMPLE_FILENAME, sample_bytes)
    st.session_state.batch_is_example = True


def _read_csv(payload: bytes, features) -> pd.DataFrame:
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = payload.decode("cp1251")
    if not text.strip():
        raise ValueError("CSV-файл пуст.")

    # Use known headers to distinguish the delimiters, including files with quoted headers.
    headers = []
    for separator in (",", ";"):
        try:
            columns = next(
                row for row in reader(StringIO(text), delimiter=separator, strict=True)
                if any(cell.strip() for cell in row)
            )
        except (CsvError, StopIteration):
            continue
        headers.append((separator, columns))
    if not headers:
        raise ValueError("В первой строке CSV должны быть названия столбцов.")
    expected = set(features)
    separator, columns = max(
        headers, key=lambda item: (len(expected.intersection(item[1])), len(item[1]))
    )
    if len(set(columns)) != len(columns):
        raise ValueError("В заголовке CSV есть повторяющиеся названия столбцов.")

    data = pd.read_csv(
        StringIO(text), sep=separator, decimal="," if separator == ";" else "."
    )
    if not isinstance(data.index, pd.RangeIndex):
        raise ValueError("Число значений в строках CSV должно совпадать с числом столбцов.")
    return data


def _predict(data, model, features, threshold):
    absent = [feature for feature in features if feature not in data.columns]
    if absent:
        raise ValueError("В CSV не хватает обязательных столбцов " + ", ".join(absent) + ".")

    model_data = data[list(features)].copy()
    for feature in features:
        label = FEATURE_LABELS.get(feature, feature)
        column = model_data[feature]
        if feature in CATEGORIES:
            # Keep original file values for export, translate only the input to the model.
            aliases = {text.casefold(): code for code, name in CATEGORIES[feature].items()
                       for text in (code, name)}
            values = column.astype("string").str.strip().str.casefold().map(aliases)
            unknown = column.notna() & values.isna()
            if unknown.any():
                row = int(np.flatnonzero(unknown)[0]) + 1
                allowed = ", ".join(CATEGORIES[feature].values())
                raise ValueError(f"В строке данных {row} не удалось распознать «{label}». "
                                 f"Используйте значения из примера или их русские названия — {allowed}.")
            model_data[feature] = values
            continue
        if not pd.api.types.is_numeric_dtype(column):
            column = column.astype("string").str.strip().str.replace(",", ".", regex=False)
            if feature in BINARY_FIELDS:
                column = column.str.casefold().replace({"да": "1", "нет": "0"})
        numeric = pd.to_numeric(column, errors="coerce").astype(float)
        low, high = numeric_limits(feature)
        if feature in BINARY_FIELDS:
            valid = numeric.isin([0, 1])
            expected = "0 или 1, «Нет» или «Да»"
        else:
            valid = np.isfinite(numeric) & (numeric >= low)
            expected = f"число от {low:g}"
            if high is not None:
                valid &= numeric <= high
                expected += f" до {high:g}"
        invalid = model_data[feature].notna() & ~valid
        if invalid.any():
            row = int(np.flatnonzero(invalid)[0]) + 1
            raise ValueError(f"В строке данных {row} для поля «{label}» укажите {expected}.")
        model_data[feature] = numeric

    positive_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(model_data)[:, positive_index]
    # A previous export can be uploaded again with the original inputs and recalculated.
    out = data.drop(columns=[*RESULT_LABELS, *RESULT_LABELS.values()], errors="ignore")
    out["risk_probability"] = probabilities
    out["risk_class"] = (out["risk_probability"] >= threshold).astype(int)
    return out


def _render_results(out, threshold):
    risk_count = int(out["risk_class"].sum())
    metric_grid([
        ("table_chart", "Строк в файле", f"{len(out):,}".replace(",", " "),
         f"Ниже порога — {len(out) - risk_count:,}".replace(",", " ")),
        ("groups", "В группе риска", f"{risk_count:,}".replace(",", " "),
         f"{risk_count / len(out):.1%} от всех строк".replace(".", ",")),
        ("query_stats", "Средний риск", format_risk(out.risk_probability.mean()),
         f"Медиана {format_risk(out.risk_probability.median())}"),
    ])

    st.subheader("Результаты проверки", anchor=False)
    st.caption(f"В группу риска входят студенты с вероятностью от {threshold:.0%}.")

    filter_col, sort_col = st.columns(2)
    filter_choice = filter_col.selectbox(
        "Группа", ["Все строки", "В группе риска", "Ниже порога"], key="batch_risk_filter"
    )
    sort_choice = sort_col.selectbox(
        "Порядок", ["Как в файле", "Сначала высокий риск", "Сначала низкий риск"],
        key="batch_risk_sort",
    )
    if filter_choice == "Все строки":
        selected = out
    else:
        selected = out[out["risk_class"] == int(filter_choice == "В группе риска")]
    if sort_choice != "Как в файле":
        selected = selected.sort_values(
            "risk_probability", ascending=sort_choice == "Сначала низкий риск", kind="stable"
        )

    if selected.empty:
        st.info("В этой группе нет строк.")
    else:
        st.caption(f"Показано {len(selected)} из {len(out)} строк.")
        preview = selected.copy()
        preview["risk_class"] = preview["risk_class"].map({0: "Ниже порога", 1: "В группе риска"})
        for column, labels in CATEGORIES.items():
            if column in preview:
                preview[column] = preview[column].map(lambda value: labels.get(value, value), na_action="ignore")
        for column in BINARY_COLUMNS:
            if column in preview:
                preview[column] = preview[column].replace({0: "Нет", 1: "Да", "0": "Нет", "1": "Да"})
        st.dataframe(
            preview,
            column_order=[*RESULT_LABELS, *(column for column in preview if column not in RESULT_LABELS)],
            column_config={
                **EXTRA_LABELS,
                **FEATURE_LABELS,
                "risk_probability": st.column_config.NumberColumn(RESULT_LABELS["risk_probability"], format="percent"),
                "risk_class": RESULT_LABELS["risk_class"],
            },
            hide_index=True,
            width="stretch",
        )

    st.download_button(
        "Скачать прогнозы CSV",
        data=out.rename(columns=RESULT_LABELS).to_csv(index=False).encode("utf-8-sig"),
        file_name="student_risk_predictions.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
        on_click="ignore",
    )
    st.caption("CSV содержит все строки в исходном порядке.")


def _column_guide(features, sample):
    """Show the model's actual input fields and local examples before upload."""
    with st.container(key="panel-schema"):
        st.html(f'<h2 class="panel-title">{symbol("view_column")} Столбцы CSV</h2>'
                f'<p class="schema-note">Для расчёта нужны все {len(features)} показателей. '
                'Названия столбцов можно скопировать из таблицы.</p>')
        sections = feature_sections(features)
        tabs = st.tabs([title for title, _ in sections])
        for tab, (_, names) in zip(tabs, sections):
            rows = []
            for name in names:
                value = sample.get(name)
                example = "—" if pd.isna(value) else str(value)
                rows.append(f'<tr><td>{escape(FEATURE_LABELS.get(name, name))}</td>'
                            f'<td><code>{escape(name)}</code></td><td>{escape(example)}</td></tr>')
            with tab:
                st.html('<table class="field-guide"><thead><tr><th>Показатель</th>'
                        '<th>Столбец в файле</th><th>Пример</th></tr></thead>'
                        f'<tbody>{"".join(rows)}</tbody></table>')


def render_batch(test_path, model, features, threshold):
    page_header("Групповая проверка", "Получите прогноз для каждого студента из одного CSV-файла.")
    try:
        sample = pd.read_csv(test_path, nrows=25)
        sample_bytes = sample.to_csv(index=False).encode("utf-8") if not sample.empty else None
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        sample_bytes = None

    state = st.session_state
    generation = state.get("batch_upload_generation", 0)
    widget_key = f"batch_upload_{generation}" if generation else "batch_upload"
    with st.container(key="panel-upload", border=True):
        st.html('<div class="section-copy"><h2>Файл с показателями</h2>'
                '<p>Заголовки столбцов должны совпадать с примером. Поля id и dropout необязательны.</p></div>')
        upload_col, example_col = st.columns([3, 1.5], vertical_alignment="center")
        upload = upload_col.file_uploader(
            "Выберите или перетащите CSV-файл",
            label_visibility="collapsed",
            type=["csv"],
            key=widget_key,
            on_change=remember_upload,
            args=(widget_key,),
        )
        with example_col:
            if sample_bytes is not None:
                st.button(
                    "Открыть пример",
                    type="primary",
                    icon=":material/preview:",
                    width="stretch",
                    on_click=_open_example,
                    args=(sample_bytes,),
                )
                st.download_button(
                    "Скачать пример",
                    data=sample_bytes,
                    icon=":material/download:",
                    file_name=SAMPLE_FILENAME,
                    mime="text/csv",
                    width="stretch",
                    on_click="ignore",
                )
            else:
                st.caption("Файл с примером сейчас недоступен.")

        source = state.get("batch_source")
        if source is not None and upload is None:
            is_example = state.get("batch_is_example", False)
            with st.container(horizontal=True, vertical_alignment="center"):
                st.text("Демонстрационные данные" if is_example else source[0])
                st.button("Закрыть пример" if is_example else "Убрать файл", on_click=forget_upload)

    if source is None:
        _column_guide(features, sample.iloc[0] if sample_bytes is not None else {})
        return

    try:
        data = _read_csv(source[1], features)
        if data.empty:
            st.warning("В файле есть заголовки, но нет строк со студентами.")
            return
        out = _predict(data, model, features, threshold)
    except pd.errors.EmptyDataError:
        st.warning("CSV-файл пуст.")
        return
    except (UnicodeError, CsvError, pd.errors.ParserError):
        st.error("Проверьте кодировку и разделители CSV. Поддерживаются запятая и точка с запятой.")
        return
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("Модель не смогла обработать файл. Проверьте столбцы и значения по примеру.")
        return

    incomplete = int(data[list(features)].isna().any(axis=1).sum())
    if incomplete:
        st.caption(f"Строк с пропусками — {incomplete}. При расчёте модель заменяет пустые поля "
                   "медианой или самой частой категорией из обучающей выборки.")
    _render_results(out, threshold)
