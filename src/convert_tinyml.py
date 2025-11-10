import tensorflow as tf
import numpy as np
import pandas as pd
import argparse
import json
import os

# We need these to re-create the vectorized data
from feature_engineering import join_text_fields
from sklearn.model_selection import train_test_split

# --- Configuration ---
MODEL_PATH = 'models/tinyml_model.h5'
CSV_PATH = 'data/failures_coarse.csv'
VOCAB_PATH = 'models/vocabulary.json'
OUTPUT_C_FILE = 'models/model.h'
# ---------------------

print(f"Loading Keras model from {MODEL_PATH}...")
# 1. Load the Keras model (this is the math-only model)
model = tf.keras.models.load_model(MODEL_PATH)

# 2. Define a "Representative Dataset"
print(f"Loading representative data from {CSV_PATH}...")
df = pd.read_csv(CSV_PATH)
df = join_text_fields(df)

# Load the vocabulary we just created
print(f"Loading vocabulary from {VOCAB_PATH}...")
with open(VOCAB_PATH, 'r', encoding='utf-8') as f:
    vocab = json.load(f)

# Create the vectorizer *tool* locally
text_vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=len(vocab),
    output_mode='int',
    output_sequence_length=model.input_shape[1], # Get sequence length from model
    vocabulary=vocab
)
print("Vocabulary loaded into new vectorizer.")

sample_text = df["TEXT_JOINED"].sample(n=min(50, len(df)), random_state=42)
sample_vectors = text_vectorizer(sample_text.to_numpy()).numpy()

def representative_data_gen():
    """A generator function for TFLite's converter"""
    for vector in sample_vectors:
        # --- THIS IS THE FIX ---
        # The data type MUST match the model's input layer (which is int64)
        yield [ np.array([vector], dtype=np.int64) ]
        # -----------------------

print(f"Representative dataset created with {len(sample_vectors)} vector samples.")

# 3. Initialize the TFLite Converter
print("Initializing TFLite converter...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# 4. Set converter options for the microcontroller
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8
]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

print("Running TFLite converter and quantizing model (this may take a minute)...")
# 5. Run the conversion
tflite_model_quant = converter.convert()

print(f"Model converted successfully! Size: {len(tflite_model_quant)} bytes.")

# 6. Format the C-Array
def bytes_to_c_array(data, var_name="model_data"):
    """Formats a byte array into a C source file."""
    s = f'unsigned char {var_name}[] = {{\n'
    for i, val in enumerate(data):
        s += f' 0x{val:02x},'
        if (i + 1) % 12 == 0:
            s += '\n'
    s += '\n};\n'
    s += f'unsigned int {var_name}_len = {len(data)};\n'
    return s

print("Formatting model as C array...")
c_model_array = bytes_to_c_array(tflite_model_quant, var_name="g_model")

# 7. Write the C file
with open(OUTPUT_C_FILE, 'w', encoding='utf-8') as f:
    f.write("#ifndef TENSORFLOW_LITE_MODEL_H_\n")
    f.write("#define TENSORFLOW_LITE_MODEL_H_\n\n")
    f.write(c_model_array)
    f.write("\n#endif  // TENSORFLOW_LITE_MODEL_H_\n")

print("----------------------------------------------------")
print(f"SUCCESS! Model converted and saved to:")
print(f"  {OUTPUT_C_FILE}")
print("----------------------------------------------------")
print("This .h file is your final AI model. You are now")
print("ready to start your STM32CubeIDE project.")