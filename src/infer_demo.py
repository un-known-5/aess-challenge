import argparse, json, sys
import pandas as pd
import joblib

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--json", help="Path to JSON with fields: Subsystem, FailureType, Symptoms, RootCause")
    return ap.parse_args()

def main():
    args = parse_args()
    pipe = joblib.load(args.model)
    with open(args.labels) as f:
        label_map = json.load(f)
    with open(args.policy) as f:
        policy = json.load(f)

    if args.json:
        with open(args.json) as f:
            sample = json.load(f)
    else:
        # Default demo sample (edit as needed)
        sample = {
            "Subsystem": "EPS",
            "FailureType": "Battery undervoltage lockout",
            "Symptoms": "VBatt below threshold; brownouts; reboots in eclipse",
            "RootCause": "Insufficient margin; high inrush; cold battery"
        }

    row = pd.DataFrame([sample])
    # Minimal preprocessing to match training columns
    if "TEXT_JOINED" in row.columns:
        row = row[["Subsystem","TEXT_JOINED"]]
    else:
        row["TEXT_JOINED"] = row[["FailureType","Symptoms","RootCause"]].astype(str).agg(" | ".join, axis=1)
        row = row[["Subsystem","TEXT_JOINED"]]

    pred = pipe.predict(row)[0]
    action = policy.get(pred, {"action_text":"(no action found)"})
    print("\n=== Inference ===")
    print("Input sample:", sample)
    print("Predicted FailureLabel:", pred)
    print("Recommended Action:", action["action_text"])

if __name__ == "__main__":
    main()
