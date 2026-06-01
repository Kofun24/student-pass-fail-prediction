from pathlib import Path
import pandas as pd

SELECTED_COLUMNS = [
    "school", "sex", "age", "address", "Medu", "Fedu", "traveltime",
    "studytime", "failures", "schoolsup", "famsup", "paid", "activities",
    "higher", "internet", "romantic", "famrel", "freetime", "goout",
    "Dalc", "Walc", "health", "absences", "course"
]

TARGET_COLUMN = "passed"


def load_student_data(csv_path: str | Path) -> pd.DataFrame:
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    return pd.read_csv(csv_path)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["parent_education"] = df["Medu"] + df["Fedu"]
    df["alcohol_score"] = df["Dalc"] + df["Walc"]
    df["study_absence_ratio"] = df["studytime"] / (df["absences"] + 1)
    df["social_score"] = df["goout"] + df["freetime"]

    return df


def get_features_and_target(df: pd.DataFrame):
    df = add_features(df)

    feature_columns = SELECTED_COLUMNS + [
        "parent_education",
        "alcohol_score",
        "study_absence_ratio",
        "social_score",
    ]

    X = df[feature_columns]
    y = df[TARGET_COLUMN]

    return X, y, feature_columns