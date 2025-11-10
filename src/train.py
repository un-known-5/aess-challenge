import argparse
import json
from collections import Counter

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from feature_engineering import make_preprocessor, join_text_fields


def ensure_min_samples(df: pd.DataFrame, label_col: str = "FailureLabel", min_per_label: int = 2) -> pd.DataFrame:
    """
    Ensure each label appears at least `min_per_label` times by simple duplication.
    This is only to make a stratified split possible; for real modeling, you should
    collect/merge more data per class.
    """
    counts = df[label_col].value_counts()
    rare_labels = counts[counts < min_per_label].index.tolist()
    if rare_labels:
        print("\n[INFO] Upsampling rare labels to have at least "
              f"{min_per_label} samples: {rare_labels}")
        add_rows = []
        for lab in rare_labels:
            rows_lab = df[df[label_col] == lab]
            # Duplicate rows until we reach min_per_label
            need = min_per_label - len(rows_lab)
            dup = rows_lab.sample(n=need, replace=True, random_state=42)
            add_rows.append(dup)
        if add_rows:
            df = pd.concat([df] + add_rows, ignore_index=True)
    return df


def main(args):
    # 1) Load CSV
    df = pd.read_csv(args.csv)
    assert "FailureLabel" in df.columns, "CSV must contain FailureLabel column"
    assert "Subsystem" in df.columns, "CSV must contain Subsystem column"

    # 2) Join text fields for TF-IDF
    df = join_text_fields(df)  # creates TEXT_JOINED from FailureType|Symptoms|RootCause

    # 3) Guarantee each label has >=2 samples (for stratified split)
    df = ensure_min_samples(df, label_col="FailureLabel", min_per_label=2)

    # 4) Build X, y
    X = df[["Subsystem", "TEXT_JOINED"]]
    y = df["CoarseLabel"].astype(str)


    # 5) Train/test split (prefer stratified; fall back if needed)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError as e:
        print("\n[WARN] Stratified split failed:", str(e))
        print("[WARN] Falling back to non-stratified split.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=None
        )

    # 6) Build pipeline: preprocessor + classifier
    pre = make_preprocessor()
    clf = LogisticRegression(max_iter=2000, class_weight=None)  # you may set class_weight="balanced" if needed

    pipe = Pipeline([
        ("prep", pre),
        ("clf", clf),
    ])

    # 7) Train
    pipe.fit(X_train, y_train)

    # 8) Evaluate
    y_pred = pipe.predict(X_test)
    print("\n=== Classification report (held-out) ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 9) Save model
    joblib.dump(pipe, args.out)
    print(f"\n[OK] Saved model to {args.out}")

    # 10) Save label map
    labels = sorted(pd.Series(y).unique().tolist())
    label_map = {lab: i for i, lab in enumerate(labels)}
    with open(args.labels, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)
    print(f"[OK] Saved label map to {args.labels}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Path to data/failures.csv")
    p.add_argument("--out", required=True, help="Path to save models/model.pkl")
    p.add_argument("--labels", required=True, help="Path to save models/label_map.json")
    main(p.parse_args())
