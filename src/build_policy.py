import argparse, json, os
import pandas as pd
from collections import defaultdict, Counter

def main(args):
    df = pd.read_csv(args.csv)
    label_col = "CoarseLabel" if "CoarseLabel" in df.columns else "FailureLabel"
    assert label_col in df.columns and "RecommendedAction" in df.columns

    grouped = defaultdict(list)
    for _, row in df.iterrows():
        grouped[str(row[label_col])].append(str(row["RecommendedAction"]))

    policy = {}
    for label, actions in grouped.items():
        action = Counter(actions).most_common(1)[0][0]
        policy[label] = {"action_text": action, "cooldown_s": 2}

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(policy, f, indent=2, ensure_ascii=False)
    print(f"Policy saved to {args.out} with {len(policy)} labels (from {label_col})")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out", required=True)
    main(p.parse_args())
