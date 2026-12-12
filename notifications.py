from __future__ import annotations

from datetime import date, datetime
from html import escape
from typing import Any, Dict, Iterable, List, Optional, Tuple

import streamlit as st

from theme import format_risk

EVENT_RISK_ZONE_CHANGE = "Изменение зоны риска"
EVENT_OVERDUE_TASKS = "Просроченные задачи"
EVENT_DEADLINE_SOON = "Приближение дедлайна"
EVENT_NEW_RECOMMENDATIONS = "Новые рекомендации"

ALL_NOTIFICATION_EVENTS: List[str] = [
    EVENT_RISK_ZONE_CHANGE,
    EVENT_OVERDUE_TASKS,
    EVENT_DEADLINE_SOON,
    EVENT_NEW_RECOMMENDATIONS,
]

ZONE_META = {
    "red": {"label": "Красная зона", "alert_text": "ВНИМАНИЕ! Красная зона. Свяжитесь с куратором!", "icon": "🔴"},
    "yellow": {"label": "Жёлтая зона", "alert_text": "Жёлтая зона. Обратите внимание на посещаемость.", "icon": "🟡"},
    "green": {"label": "Низкий риск", "alert_text": "Вы в безопасности. Так держать!", "icon": "🟢"},
}


def init_notification_state() -> None:
    """Инициализирует состояние модуля push-уведомлений в st.session_state."""
    defaults: Dict[str, Any] = {
        "notifications": [],
        "push_enabled": True,
        "red_threshold": 0.7,
        "yellow_threshold": 0.4,
        "enabled_events": list(ALL_NOTIFICATION_EVENTS),
        "last_risk_zone": None,
        "notified_task_events": set(),
        "low_percentile_notified": False,
        "notification_seq": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _effective_thresholds() -> Tuple[float, float]:
    """Возвращает корректную пару порогов (yellow, red) из настроек."""
    init_notification_state()
    red = float(st.session_state.red_threshold)
    yellow = float(st.session_state.yellow_threshold)
    if yellow >= red:
        yellow = max(0.2, round(red - 0.05, 2))
    return yellow, red


def get_risk_zone(risk: float) -> str:
    """Определяет зону риска ('red', 'yellow' или 'green') с учётом порогов."""
    yellow_threshold, red_threshold = _effective_thresholds()
    if risk >= red_threshold:
        return "red"
    if risk >= yellow_threshold:
        return "yellow"
    return "green"


def is_event_enabled(event_name: str) -> bool:
    """Проверяет, включено ли выбранное событие в настройках сайдбара."""
    init_notification_state()
    return event_name in st.session_state.enabled_events


def _push_toast(message: str, icon: str) -> None:
    """Показывает st.toast, если push-уведомления включены."""
    init_notification_state()
    if st.session_state.push_enabled:
        st.toast(message, icon=icon)


def add_notification(zone: str, title: str, text: str) -> Dict[str, Any]:
    """Сохраняет новое уведомление в st.session_state.notifications."""
    init_notification_state()
    normalized_zone = zone if zone in ZONE_META else "yellow"
    st.session_state.notification_seq += 1
    item: Dict[str, Any] = {
        "id": st.session_state.notification_seq,
        "zone": normalized_zone,
        "title": title,
        "text": text,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "read": False,
    }
    st.session_state.notifications.append(item)
    return item


def check_risk_alert(risk: float, name: str) -> str:
    """Показывает st.toast по зоне риска и сохраняет уведомление в историю."""
    init_notification_state()
    zone = get_risk_zone(risk)
    meta = ZONE_META[zone]
    icon = meta["icon"]
    base_message = meta["alert_text"]
    full_text = f"{name} (риск {format_risk(risk)}): {base_message}"

    add_notification(
        zone=zone,
        title=f"Проверка риска · {meta['label']}",
        text=full_text,
    )
    _push_toast(base_message, icon=icon)
    st.session_state.last_risk_zone = zone
    return zone


def notify_risk_zone_change(risk: float, name: str) -> Optional[str]:
    """Отслеживает смену зоны риска и отправляет уведомление при переходе."""
    init_notification_state()
    current_zone = get_risk_zone(risk)
    previous_zone = st.session_state.last_risk_zone

    if previous_zone is None:
        st.session_state.last_risk_zone = current_zone
        return None

    if current_zone != previous_zone:
        st.session_state.last_risk_zone = current_zone
        if is_event_enabled(EVENT_RISK_ZONE_CHANGE):
            prev_label = ZONE_META[previous_zone]["label"]
            curr_meta = ZONE_META[current_zone]
            text = (
                f"Студент {name} перешёл из «{prev_label}» в «{curr_meta['label']}» "
                f"(риск {format_risk(risk)}). {curr_meta['alert_text']}"
            )
            add_notification(
                zone=current_zone,
                title=EVENT_RISK_ZONE_CHANGE,
                text=text,
            )
            _push_toast(
                f"{EVENT_RISK_ZONE_CHANGE}: {prev_label} → {curr_meta['label']} ({format_risk(risk)})",
                icon=curr_meta["icon"],
            )
            return current_zone
    return None


def notify_tracker_deadlines(tasks: Iterable[Dict[str, Any]], *, show_toasts: bool = True) -> None:
    """Точечный хук для трекера: предупреждает о дедлайнах < 2 дней и просрочках."""
    init_notification_state()
    today = date.today()
    notified: set = st.session_state.notified_task_events

    for task in tasks:
        task_id = task.get("id")
        title = task.get("title", "Задача")
        deadline = task.get("deadline")
        done = bool(task.get("done", False))

        overdue_key = f"overdue:{task_id}"
        soon_key = f"soon:{task_id}"

        if done:
            notified.discard(overdue_key)
            notified.discard(soon_key)
            continue

        if not isinstance(deadline, date):
            continue

        days_left = (deadline - today).days

        if days_left < 0:
            notified.discard(soon_key)
            if is_event_enabled(EVENT_OVERDUE_TASKS) and overdue_key not in notified:
                notified.add(overdue_key)
                overdue_days = abs(days_left)
                text = (
                    f"Задача «{title}» просрочена на {overdue_days} дн. "
                    f"(дедлайн был {deadline.strftime('%d.%m.%Y')})."
                )
                add_notification("red", EVENT_OVERDUE_TASKS, text)
                if show_toasts:
                    _push_toast(f"{EVENT_OVERDUE_TASKS}: «{title}» (-{overdue_days} дн.)", icon=":material/error:")
        elif days_left < 2:
            notified.discard(overdue_key)
            if is_event_enabled(EVENT_DEADLINE_SOON) and soon_key not in notified:
                notified.add(soon_key)
                when_text = "сегодня" if days_left == 0 else "завтра"
                text = (
                    f"До сдачи задачи «{title}» меньше 2 дней — дедлайн {when_text} "
                    f"({deadline.strftime('%d.%m.%Y')})."
                )
                add_notification("yellow", EVENT_DEADLINE_SOON, text)
                if show_toasts:
                    _push_toast(f"{EVENT_DEADLINE_SOON}: «{title}» ({when_text})", icon=":material/schedule:")


def notify_stats_percentile(percentile: float) -> None:
    """Точечный хук для сравнения с потоком: < 30-го перцентиля → Новые рекомендации."""
    init_notification_state()
    if percentile < 30:
        if (
            is_event_enabled(EVENT_NEW_RECOMMENDATIONS)
            and not st.session_state.low_percentile_notified
        ):
            st.session_state.low_percentile_notified = True
            text = (
                f"Ваш показатель ниже 30-го перцентиля потока ({percentile:.0f}-й перцентиль). "
                "Рекомендуем запланировать консультацию с преподавателем и закрыть приоритетные задачи."
            )
            add_notification("yellow", EVENT_NEW_RECOMMENDATIONS, text)
            _push_toast(
                f"{EVENT_NEW_RECOMMENDATIONS}: показатель ниже 30-го перцентиля ({percentile:.0f}%)",
                icon=":material/lightbulb:",
            )
    else:
        st.session_state.low_percentile_notified = False


def notify_ai_tutor_score(score: int, question_title: str = "") -> None:
    """Точечный хук для ИИ-тренажёра: оценка < 50 → Новые рекомендации."""
    init_notification_state()
    if score < 50 and is_event_enabled(EVENT_NEW_RECOMMENDATIONS):
        topic_suffix = f" по теме «{question_title}»" if question_title else ""
        text = (
            f"Оценка на ИИ-тренажёре{topic_suffix} составила {score}/100 (< 50). "
            "Изучите советы ИИ-наставника и повторите ключевые термины перед экзаменом."
        )
        add_notification("yellow", EVENT_NEW_RECOMMENDATIONS, text)
        _push_toast(
            f"{EVENT_NEW_RECOMMENDATIONS}: оценка ИИ-тренажёра {score}/100 — повторите материал",
            icon=":material/menu_book:",
        )


def _store_setting(key):
    st.session_state[key] = st.session_state[f"setting_{key}"]


def _setting(key):
    widget = f"setting_{key}"
    st.session_state.setdefault(widget, st.session_state[key])
    return {"key": widget, "on_change": _store_setting, "args": (key,)}


def render_sidebar_settings() -> None:
    """Единые настройки для всех страниц и варианта приложения с вкладками."""
    with st.sidebar.expander("Настройки", icon=":material/tune:"):
        render_settings()


def render_settings():
    init_notification_state()
    st.toggle("🔔 Push-уведомления", **_setting("push_enabled"))
    st.multiselect("Отслеживаемые события", ALL_NOTIFICATION_EVENTS, **_setting("enabled_events"))
    st.divider()
    st.markdown("**Пороги уведомлений**")
    st.slider("Порог красной зоны", 0.5, 0.9, step=0.05, **_setting("red_threshold"))
    st.slider("Порог жёлтой зоны", 0.2, 0.6, step=0.05, **_setting("yellow_threshold"))
    st.caption("Пороги меняют зону уведомлений. Порог самой модели сохраняется.")
    if st.session_state.yellow_threshold >= st.session_state.red_threshold:
        yellow, _ = _effective_thresholds()
        st.warning(f"Пороги пересекаются. Нижний порог временно установлен на {yellow:.0%}.")


def _mark_all_read() -> None:
    for item in st.session_state.notifications:
        item["read"] = True


def _mark_one_read(notification_id: int) -> None:
    for item in st.session_state.notifications:
        if item["id"] == notification_id:
            item["read"] = True
            break


def _clear_notifications() -> None:
    st.session_state.notifications = []


def render_notification_center(
    current_risk: Optional[float] = None,
    student_name: str = "Иван И.",
    *,
    risk: Optional[float] = None,
    name: Optional[str] = None,
) -> None:
    """Показывает риск профиля и историю уведомлений за сессию."""
    init_notification_state()

    resolved_risk = risk if risk is not None else current_risk
    resolved_name = name if name is not None else student_name
    if resolved_risk is None:
        st.info("Сначала рассчитайте прогноз или задайте значение в профиле.")
    else:
        notify_risk_zone_change(resolved_risk, resolved_name)
        zone = get_risk_zone(resolved_risk)
        meta = ZONE_META[zone]
        banner = {"red": st.error, "yellow": st.warning, "green": st.success}[zone]
        banner(f"Риск {format_risk(resolved_risk)} · {meta['alert_text']}", icon=meta["icon"])
        yellow, red = _effective_thresholds()
        st.html(f'<div class="support-desc">{escape(resolved_name)} · Зона внимания от {yellow:.0%}, '
                f'высокий риск от {red:.0%}.</div>')

    entries = st.session_state.notifications
    count, check = st.columns([1, 1.5], vertical_alignment="center")
    # Render the toast inside the dialog, outside the widget callback.
    if check.button("🔄 Проверить мой риск", key="check_my_risk_btn", width="stretch",
                    disabled=resolved_risk is None):
        check_risk_alert(resolved_risk, resolved_name)
    unread = sum(not item["read"] for item in entries)
    count.metric("Непрочитанные", unread)
    st.divider()
    with st.expander("📜 История уведомлений", expanded=True):
        recent = list(reversed(entries[-10:]))
        if len(entries) > 10:
            st.caption(f"Показаны 10 последних из {len(entries)}. Счётчик учитывает всю историю.")
        if not recent:
            st.info("Уведомления о задачах, рекомендациях и смене зоны появятся здесь.")
            return
        with st.container(horizontal=True):
            st.button("Прочитать все", icon=":material/done_all:", key="mark_all_notifications_read",
                      on_click=_mark_all_read, disabled=not unread)
            st.button("Очистить", icon=":material/delete_outline:", key="clear_all_notifications",
                      on_click=_clear_notifications)
        for item in recent:
            card_class = "notif-card" if item["read"] else "notif-card notif-card-unread"
            st.html(f'<article class="{card_class}"><strong>{escape(item["title"])}</strong>'
                    f' · <small>{escape(item["timestamp"])}</small><div class="support-desc">'
                    f'{escape(item["text"])}</div></article>')
            if not item["read"]:
                st.button("Прочитано", key=f"mark_read_{item['id']}", type="tertiary",
                          on_click=_mark_one_read, args=(item["id"],))
