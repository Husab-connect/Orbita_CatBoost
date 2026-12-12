"""Shared field names and input limits for individual and batch diagnostics."""

# Русские подписи для интерфейса. Внутренние имена признаков модели не меняются.
FEATURE_LABELS = {
    "age_at_enrollment": "Возраст при поступлении, лет",
    "gender": "Пол",
    "international": "Иностранный студент",
    "first_generation": "Первый в семье получает высшее образование",
    "scholarship": "Наличие стипендии",
    "program": "Образовательная программа",
    "high_school_gpa": "Средний балл в школе (GPA)",
    "admission_score": "Балл вступительного испытания",
    "attendance_pct": "Посещаемость, %",
    "study_hours_week": "Самостоятельная учёба, ч/нед",
    "part_time_job_hours": "Работа, ч/нед",
    "lms_logins_week": "Входы в LMS, раз/нед",
    "ai_tool_hours_week": "Использование ИИ, ч/нед",
    "stress_index": "Уровень стресса (1–10)",
    "commute_km": "Расстояние до вуза, км",
    "financial_aid_usd_k": "Финансовая помощь, тыс. $",
    "tuition_debt": "Просрочка оплаты обучения",
    "sem1_gpa": "GPA за первый семестр",
    "sem1_credits_passed_pct": "Сданные кредиты, %",
}
BINARY_LABELS = {0: "Нет", 1: "Да"}
GENDER_LABELS = {"Male": "Мужской", "Female": "Женский", "Non-binary": "Небинарный"}
PROGRAM_LABELS = {
    "Law": "Юриспруденция",
    "Computer Science": "Компьютерные науки",
    "Business": "Бизнес",
    "Engineering": "Инженерия",
    "Arts & Humanities": "Искусство и гуманитарные науки",
    "Health Sciences": "Медицинские науки",
    "Education": "Педагогика",
    "Natural Sciences": "Естественные науки",
}

CATEGORIES = {"gender": GENDER_LABELS, "program": PROGRAM_LABELS}
BINARY_FIELDS = ("international", "first_generation", "scholarship", "tuition_debt")
SCHOOL_GRADE_FIELD = "high_school_gpa"


def school_grade_to_gpa(value):
    return float(value) - 1.0


def gpa_to_school_grade(value):
    return float(value) + 1.0

LIMITS = {
    "attendance_pct": (0.0, 100.0),
    "sem1_credits_passed_pct": (0.0, 100.0),
    "stress_index": (1.0, 10.0),
    "sem1_gpa": (2.0, 5.0),
    "high_school_gpa": (0.0, 4.0),
    "age_at_enrollment": (1.0, None),
}


def numeric_limits(feature):
    return LIMITS.get(feature, (0.0, None))


FEATURE_GROUPS = [
    (
        "Учёба",
        [
            "sem1_gpa",
            "sem1_credits_passed_pct",
            "attendance_pct",
            "study_hours_week",
            "lms_logins_week",
            "ai_tool_hours_week",
        ],
    ),
    (
        "Финансы и нагрузка",
        [
            "tuition_debt",
            "financial_aid_usd_k",
            "scholarship",
            "part_time_job_hours",
            "stress_index",
            "commute_km",
        ],
    ),
    (
        "Профиль",
        [
            "program",
            "high_school_gpa",
            "admission_score",
            "age_at_enrollment",
            "gender",
            "international",
            "first_generation",
        ],
    ),
]

def feature_sections(features):
    """Use one field order for manual entry and the CSV guide."""
    groups = list(FEATURE_GROUPS)
    remaining = [f for f in features if not any(f in names for _, names in groups)]
    if remaining:
        groups.append(("Дополнительно", remaining))
    return [(title, [f for f in names if f in features])
            for title, names in groups if any(f in features for f in names)]
