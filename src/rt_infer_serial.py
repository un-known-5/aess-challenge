import argparse, json, time, joblib, pandas as pd
from feature_engineering import join_text_fields
try:
    import serial  # pip install pyserial
except ImportError:
    serial = None

def load_artifacts(model_path, policy_path):
    pipe = joblib.load(model_path)
    with open(policy_path, "r", encoding="utf-8") as f:
        policy = json.load(f)
    return pipe, policy

def predict_label(pipe, sample_dict):
    # Build row like infer_demo
    row = pd.DataFrame([sample_dict])
    row["TEXT_JOINED"] = row[["FailureType","Symptoms","RootCause"]].astype(str).agg(" | ".join, axis=1)
    row = row[["Subsystem","TEXT_JOINED"]]
    # Predict & get pseudo-confidence (LogReg predict_proba if available)
    label = pipe.predict(row)[0]
    conf = 0.85
    if hasattr(pipe[-1], "predict_proba"):
        import numpy as np
        proba = pipe.predict_proba(row)[0]
        classes = pipe[-1].classes_
        conf = float(proba[list(classes).index(label)])
    return label, conf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/model.pkl")
    ap.add_argument("--policy", default="models/policy.json")
    ap.add_argument("--port", default="COM3", help="Serial port to MCU (e.g., COM3 or /dev/ttyUSB0)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--interval_ms", type=int, default=1000)
    ap.add_argument("--json", help="Path to a JSON sample to repeat, else uses a default EPS example")
    args = ap.parse_args()

    pipe, policy = load_artifacts(args.model, args.policy)

    # Prepare sample input (you can swap this for live telemetry later)
    if args.json:
        with open(args.json, "r", encoding="utf-8") as f:
            sample = json.load(f)
    else:
        sample = {
            "Subsystem": "EPS",
            "FailureType": "Battery undervoltage lockout",
            "Symptoms": "VBatt below threshold; brownouts; reboots in eclipse",
            "RootCause": "Insufficient margin; high inrush; cold battery"
        }

    # Open serial (or print only if pyserial missing)
    ser = None
    if serial is not None:
        try:
            ser = serial.Serial(args.port, args.baud, timeout=0.1)
            print(f"[OK] Opened serial {args.port} @ {args.baud}")
        except Exception as e:
            print(f"[WARN] Could not open serial port: {e}\nPrinting messages only.")

    try:
        while True:
            label, conf = predict_label(pipe, sample)
            msg = {"label": label, "conf": round(conf, 3)}
            action = policy.get(label, {}).get("action_text", "(no action)")
            msg_str = json.dumps(msg)
            print(f"TX: {msg_str}  | action -> {action}")
            if ser:
                ser.write((msg_str + "\n").encode("utf-8"))
            time.sleep(args.interval_ms / 1000.0)
    except KeyboardInterrupt:
        pass
    finally:
        if ser:
            ser.close()

if __name__ == "__main__":
    main()
