from typing import List, Tuple
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

TEXT_COLS = ["Symptoms", "RootCause", "FailureType"]
CAT_COLS = ["Subsystem"]

def make_preprocessor() -> ColumnTransformer:
    # Text: TF-IDF (character + word level) to be resilient to messy text
    text_union = TfidfVectorizer(ngram_range=(1,2), min_df=1, max_features=8000)
    # Categorical: one-hot for 'Subsystem'
    cat_ohe = OneHotEncoder(handle_unknown="ignore")
    pre = ColumnTransformer(
        transformers=[
            ("txt", text_union, "TEXT_JOINED"),
            ("cat", cat_ohe, CAT_COLS),
        ],
        remainder="drop",
        sparse_threshold=0.3
    )
    return pre

def join_text_fields(df):
    # Join selected text columns into one for TF-IDF
    df = df.copy()
    def _row_join(row):
        parts = [str(row.get(c, "")) for c in TEXT_COLS]
        return " | ".join(parts)
    df["TEXT_JOINED"] = df.apply(_row_join, axis=1)
    return df
