"""Same feature engineering and encoding as in our Week 2 notebook."""
import pandas as pd

BINARY_MAPS = {
    "school": {"GP": 0, "MS": 1},
    "sex": {"F": 0, "M": 1},
    "address": {"R": 0, "U": 1},
    "famsize": {"LE3": 0, "GT3": 1},
    "Pstatus": {"A": 0, "T": 1},
    **{c: {"no": 0, "yes": 1} for c in
       ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]},
}

# the first (alphabetical) category is dropped, like get_dummies(drop_first=True)
CATEGORIES = {
    "Mjob": ["at_home", "health", "other", "services", "teacher"],
    "Fjob": ["at_home", "health", "other", "services", "teacher"],
    "reason": ["course", "home", "other", "reputation"],
    "guardian": ["father", "mother", "other"],
}

NUMERIC = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime",
           "goout", "Dalc", "Walc", "health", "G1", "G2", "G3",
           "alc_weighted", "parents_edu", "grade_trend"]


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the 32 raw columns into the 45 model inputs."""
    df = raw.copy()
    df["alc_weighted"] = (5 * df["Dalc"] + 2 * df["Walc"]) / 7
    df["parents_edu"] = df["Medu"] + df["Fedu"]
    df["grade_trend"] = df["G2"] - df["G1"]
    df["any_failure"] = (df["failures"] > 0).astype(int)
    for col, mapping in BINARY_MAPS.items():
        df[col] = df[col].map(mapping)
    for col, values in CATEGORIES.items():
        for value in values[1:]:
            df[f"{col}_{value}"] = (df[col] == value).astype(int)
    return df.drop(columns=list(CATEGORIES))
