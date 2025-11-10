import joblib 
from micromlgen import port

# === Imports needed by Joblib to load the model ===
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from feature_engineering import make_preprocessor, join_text_fields
from typing import List, Tuple 
# =================================================


# --- Configuration ---
MODEL_PATH = 'models/model.pkl'
OUTPUT_C_FILE = 'models/model.h'
# --- End Configuration ---

print(f"Loading model pipeline from {MODEL_PATH}...")

# 1. Load your trained .pkl model using joblib
with open(MODEL_PATH, 'rb') as f:
    model_pipeline = joblib.load(f) # Use joblib.load

print("Model pipeline loaded successfully.")

# 2. Extract JUST the classifier step
#    'clf' is the name you gave it in train.py
print("Extracting classifier from pipeline...")
classifier = model_pipeline.named_steps['clf']

# 3. Port ONLY the classifier
print(f"Converting classifier to C code...")
c_code = port(classifier, classname='CubeSatAI') 

# Save the C code to the output file
with open(OUTPUT_C_FILE, 'w') as f:
    f.write(c_code)

print("----------------------------------------------------")
print(f"SUCCESS! Model converted and saved to:")
print(f"  {OUTPUT_C_FILE}")
print("----------------------------------------------------")