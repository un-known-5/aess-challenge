# CubeSat AI Guardian (TinyML Project)

This repo trains a **TinyML** model to **detect mission failure types** from telemetry text. It then converts that model into a C-array (`.h` file) for use on a microcontroller.

It also includes a policy builder to map predicted labels to a **deterministic hardware action** (policy).

## What it includes

- `data/failures_coarse.csv` — Your curated dataset (130+ rows across EPS, COMMS, OBC, ADCS, Thermal).

### Recommended TinyML Workflow
- `src/train_tinyml.py` — Trains a `TensorFlow/Keras` model and exports:
    - `models/tinyml_model.h5` (The AI model)
    - `models/vocabulary.json` (The model's text "dictionary")
    - `models/label_map.json` (The class names)
- `src/convert_tinyml.py` — Converts the `.h5` model into a C-array (`models/model.h`) for your microcontroller.
- `src/infer_tinyml.py` — Runs inference on a sample JSON and returns the **predicted FailureLabel** and **action**.

### Policy & Helpers
- `src/build_policy.py` — Builds `models/policy.json` mapping `CoarseLabel -> RecommendedAction`.
- `src/feature_engineering.py` — Shared text-joining functions.

### Legacy scikit-learn Workflow
- `src/train.py` — trains an older `scikit-learn` pipeline.
- `src/infer_demo.py` — demo script for the `scikit-learn` model.

---

## Quickstart (TinyML Workflow)

This is the main workflow to train your model and get the final C-file for your hardware.

```bash
# 1) Create a virtual environment (optional)
python3 -m venv .venv
source .venv/bin/activate

# 2) Install deps
pip install -r requirements.txt

# 3) Build policy from your COARSE CSV
#    (This maps "EPS_POWER" -> "action_text")
python src/build_policy.py --csv data/failures_coarse.csv --out models/policy.json

# 4) Train the TinyML model
#    (This creates the .h5 model AND vocabulary.json)
python src/train_tinyml.py --csv data/failures_coarse.csv --labels models/label_map.json --out_model models/tinyml_model.h5 --epochs 50

# 5) Test the model on your PC
#    (This uses the .h5 model to test 'sample_eps.json')
python src/infer_tinyml.py --model models/tinyml_model.h5 --labels models/label_map.json --vocab models/vocabulary.json --policy models/policy.json --json sample_eps.json

# 6) Convert the model to C code
#    (This creates the final 'models/model.h' for your STM32)
python src/convert_tinyml.py