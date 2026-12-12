from base64 import b64encode
from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ASSETS = Path(__file__).resolve().parent / "assets"
COLORS = {"violet": "#6558EB", "indigo": "#393596", "coral": "#E36A54"}


@lru_cache(maxsize=6)
def image_url(filename):
    data = b64encode((ASSETS / filename).read_bytes()).decode("ascii")
    return "data:image/jpeg;base64," + data


def apply_theme():
    # Streamlit 1.50 starts with an English document even for Russian apps.
    # Set the language on the app itself so it also applies to native widgets.
    components.html("""
        <script id="orbita-locale">
          const doc = window.parent.document;
          doc.documentElement.lang = "ru";
          doc.documentElement.translate = false;
          doc.documentElement.classList.add("notranslate");
          if (!doc.head.querySelector('meta[name="google"][content="notranslate"]')) {
            const tag = doc.createElement("meta");
            tag.name = "google";
            tag.content = "notranslate";
            doc.head.appendChild(tag);
          }
        </script>
        """, height=0, width=0, tab_index=-1)
    styles = "\n".join((ASSETS / name).read_text(encoding="utf-8")
                       for name in ("material-icons.css", "workspace.css"))
    st.html(f"<style>{styles}</style>")


def symbol(name):
    return (f'<span class="orb-symbol notranslate" style="--glyph:var(--icon-{escape(name)})" '
            'translate="no" aria-hidden="true"></span>')


def brand():
    st.logo(str(ASSETS / "orbita.svg"), size="large")


def avatar(name):
    if name == "Иван И.":
        return f'<img class="avatar" alt="" src="{image_url("ivan.jpg")}">'
    initials = "".join(word[0].upper() for word in name.split()[:2]) or "С"
    return f'<span class="avatar">{escape(initials)}</span>'


def rail_profile(name):
    st.html(f"""
        <div class="rail-scene"><img src="{image_url("observatory.jpg")}" alt=""></div>
        <div class="rail-person">{avatar(name)}
          <div><strong>{escape(name)}</strong><small>Студент</small></div>
        </div>""")


def breadcrumbs(section):
    st.html(f'<div class="crumb">{symbol("grid_view")}<span class="crumb-root">Рабочее пространство</span>'
            f'<span class="compact-brand">Орбита</span>{symbol("chevron_right")}<b>{escape(section)}</b></div>',
            width="content")


def diagnostic_header(feature_count):
    st.html(f"""
        <section class="hero">
          <img alt="" class="hero-image" src="{image_url("orbit-reader.jpg")}">
          <div class="hero-copy">
            <h1>Диагностика студента</h1>
            <p>Оцените риск отчисления и получите <br>индивидуальный план поддержки.</p>
            <div class="hero-meta" lang="ru" translate="no">
              <span>{symbol("tune")} {feature_count} показателей</span>
              <i aria-hidden="true"></i>
              <span>{symbol("school")} 1-й семестр</span>
            </div>
          </div>
        </section>""")


def page_header(title, description, *, artwork="satellite.jpg"):
    st.html(f"""
        <section class="hero section-hero {'cabinet-hero' if artwork == 'orbit-reader.jpg' else ''}">
          <img alt="" class="hero-image" src="{image_url(artwork)}">
          <div class="hero-copy"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>
        </section>""")


def format_risk(probability):
    if 0 < probability < .001:
        return "менее 0,1%"
    if .999 < probability < 1:
        return "более 99,9%"
    return f"{probability:.1%}".replace(".", ",")


def profile_card(name, row, program):
    indicators = (
        ("GPA из 4", "sem1_gpa", 4, ".2f", ""),
        ("Посещения", "attendance_pct", 100, ".1f", "%"),
        ("Кредиты", "sem1_credits_passed_pct", 100, ".1f", "%"),
    )
    meters = []
    for label, field, maximum, spec, unit in indicators:
        if field in row:
            value = format(row[field], spec).replace(".", ",") + unit
            percent = max(0, min(100, 100 * row[field] / maximum))
            meters.append(f'<div class="indicator"><div class="dial" style="--value:{percent:.2f}%">'
                          f'<b>{value}</b></div><span>{label}</span></div>')
    st.html(f"""
        <section class="snapshot">
          <h2 class="panel-title">{symbol("donut_large")} Сводка и прогноз</h2>
          <div class="identity">{avatar(name)}<div>
            <strong>{escape(name or 'Студент')}</strong><small>{escape(program)}</small></div></div>
          <div class="meters">{"".join(meters)}</div>
        </section>""")


MODEL_NAMES = {
    "LogisticRegression": "Logistic Regression",
    "RandomForest": "Random Forest",
    "MLP_neural_network": "MLP",
    "CatBoost": "CatBoost",
}


def model_label(model_name):
    return MODEL_NAMES.get(model_name, model_name)


def model_summary(model_name, threshold):
    st.html(f'<div class="model-summary">{symbol("model_training")}'
            f'<div><strong>{escape(model_label(model_name))}</strong><small>Модель относит студента к группе риска при оценке от {threshold:.0%}.</small></div></div>')


def show_forecast(risk, zone, threshold):
    zones = {
        "green": ("Низкий риск", "calm"),
        "yellow": ("Зона внимания", "watch"),
        "red": ("Высокий риск", "urgent"),
    }
    label, tone = zones[zone]
    message = ("Стоит обсудить поддержку со студентом." if risk >= threshold
               else f"Ниже порога модели ({threshold:.0%}).")
    st.html(f"""
        <section class="forecast-head {tone}" aria-live="polite">
          <div>Риск отчисления<span class="status {tone}">{label}</span></div>
          <h2>{format_risk(risk)}</h2>
          <div class="forecast-track"><i style="width:{risk:.3%}"></i>
            <span style="left:{threshold:.3%}"></span></div>
          <p>{message}</p>
        </section>""")


def show_plan(actions, model_name, threshold):
    with st.container(key="panel-plan"):
        st.html(f'<h3 class="panel-title">{symbol("checklist")} План поддержки</h3>')
        blocks = "".join(
            f'<div class="support-card"><div class="support-title">{escape(title)}</div>'
            f'<div class="support-desc">{escape(description)}</div></div>'
            for title, description in actions
        )
        st.html(f'<div class="plan-actions">{blocks}</div>')
        st.caption(f"{model_label(model_name)} · Порог группы риска — {threshold:.0%}. "
                   "Зона уведомлений зависит от настроек профиля.")


def metric_grid(items):
    cards = []
    for icon, label, value, note in items:
        cards.append(
            f'<div class="stat"><div class="stat-name">{symbol(icon)}{escape(label)}</div>'
            f'<strong>{escape(value)}</strong><small>{escape(note)}</small></div>'
        )
    layout = "stat-grid three" if len(cards) == 3 else "stat-grid"
    st.html(f'<div class="{layout}">' + "".join(cards) + "</div>")


def style_plot(fig, title, height=350, bottom_margin=35):
    fig.update_layout(
        template="plotly_white", title=dict(text=title, x=0, xanchor="left",
                                           font=dict(size=16, color="#292239")),
        font=dict(family="Arial, sans-serif", size=12, color="#625B70"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=height, margin=dict(l=12, r=16, t=52, b=bottom_margin),
        hoverlabel=dict(bgcolor="white", font=dict(color="#292239")),
    )
    fig.update_xaxes(gridcolor="#ECE9F1", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#ECE9F1", zeroline=False, automargin=True)
    return fig
